package server

import (
	"bytes"
	"context"
	"encoding/json"
	"fmt"
	"io"
	"net/http"
	"strings"
	"time"

	"github.com/jonathanhecl/prompt-shredder/internal/memory"
	"github.com/jonathanhecl/prompt-shredder/internal/rewrite"
)

type toolCall struct {
	ID       string `json:"id"`
	Type     string `json:"type"`
	Function struct {
		Name      string `json:"name"`
		Arguments string `json:"arguments"`
	} `json:"function"`
}

type finalChatResp struct {
	ID      string `json:"id"`
	Object  string `json:"object"`
	Created int64  `json:"created"`
	Model   string `json:"model"`
	Choices []struct {
		Index        int             `json:"index"`
		Message      json.RawMessage `json:"message"`
		FinishReason string          `json:"finish_reason"`
	} `json:"choices"`
	Usage json.RawMessage `json:"usage"`
	Error *struct {
		Message string `json:"message"`
	} `json:"error,omitempty"`
}

type assistantMsg struct {
	Raw          json.RawMessage
	ContentRaw   json.RawMessage
	ToolCalls    []toolCall
	FinishReason string
}

// handleChat is the orchestrating entrypoint: it maintains the shadow session
// with the final model and projects tool calls and results in both directions.
func (s *Server) handleChat(w http.ResponseWriter, r *http.Request) {
	started := time.Now()
	body, err := readRequestBody(r)
	if err != nil {
		writeError(w, http.StatusBadRequest, err.Error())
		return
	}

	var req map[string]json.RawMessage
	if err := json.Unmarshal(body, &req); err != nil {
		writeError(w, http.StatusBadRequest, "invalid JSON body: "+err.Error())
		return
	}

	var harnessMsgs []json.RawMessage
	if raw, ok := req["messages"]; ok {
		if err := json.Unmarshal(raw, &harnessMsgs); err != nil {
			writeError(w, http.StatusBadRequest, "messages is not an array: "+err.Error())
			return
		}
	}
	if len(harnessMsgs) == 0 {
		writeError(w, http.StatusBadRequest, "messages is required")
		return
	}

	modelAlias := s.cfg.Final.Model
	if raw, ok := req["model"]; ok {
		var m string
		if json.Unmarshal(raw, &m) == nil && m != "" {
			modelAlias = m
		}
	}
	stream := false
	if raw, ok := req["stream"]; ok {
		_ = json.Unmarshal(raw, &stream)
	}
	includeUsage := false
	if raw, ok := req["stream_options"]; ok {
		var so struct {
			IncludeUsage bool `json:"include_usage"`
		}
		_ = json.Unmarshal(raw, &so)
		includeUsage = so.IncludeUsage
	}

	trace := Trace{
		ID:             newTraceID(),
		StartedAt:      started,
		Status:         "in_progress",
		Stream:         stream,
		Model:          s.cfg.Final.Model,
		CensorEnabled:  s.cfg.Rewrite.IsEnabled(),
		CensorModel:    s.cfg.Censor.Model,
		HarnessRequest: truncate(string(body), traceFieldLimit),
	}
	key := sessionKey(r, req, harnessMsgs)
	trace.SessionKey = key
	s.traces.Put(trace)

	sess := s.sessions.getOrCreate(key)
	sess.mu.Lock()
	defer sess.mu.Unlock()
	next := sess.snapshot()

	useCensor := s.censor != nil && s.cfg.Rewrite.IsEnabled()
	censorTurn := false
	fresh := !next.initialized || len(harnessMsgs) < next.lastHarnessLen
	if fresh {
		lastUser := -1
		for i := len(harnessMsgs) - 1; i >= 0; i-- {
			if roleOf(harnessMsgs[i]) == "user" {
				lastUser = i
				break
			}
		}
		next.shadow = nil
		next.files = make(map[string]*FakeFile)
		next.pending = nil
		next.censorMsgs = nil
		next.censorPending = nil
		next.plan = nil
		next.mem = memory.New()
		next.realPrompt = ""
		next.initialized = true
		next.lastHarnessLen = 0
		next.lastTask = ""
		if lastUser >= 0 {
			if useCensor {
				s.startCensorTurn(next, harnessMsgs[lastUser], &trace)
				censorTurn = true
			} else {
				proj := s.projectUser(r.Context(), next, harnessMsgs[lastUser], &trace)
				s.startFinalTask(next, contentTextOfMsg(proj))
			}
			next.lastHarnessLen = len(harnessMsgs)
		} else {
			next.shadow = []json.RawMessage{mustMarshal(map[string]string{"role": "system", "content": FinalSystemPrompt})}
			next.shadow = append(next.shadow, harnessMsgs...)
			next.lastHarnessLen = len(harnessMsgs)
		}
	} else {
		for i := next.lastHarnessLen; i < len(harnessMsgs); i++ {
			switch roleOf(harnessMsgs[i]) {
			case "user":
				next.pending = nil
				next.plan = nil
				if useCensor {
					s.startCensorTurn(next, harnessMsgs[i], &trace)
					censorTurn = true
				} else {
					proj := s.projectUser(r.Context(), next, harnessMsgs[i], &trace)
					s.startFinalTask(next, contentTextOfMsg(proj))
				}
			case "tool":
				if cp := next.findCensorPending(toolCallID(harnessMsgs[i])); cp != nil {
					next.censorMsgs = append(next.censorMsgs, harnessMsgs[i])
					next.removeCensorPending(cp.ID)
					censorTurn = true
				} else {
					next.shadow = append(next.shadow, s.projectToolResult(r.Context(), next, harnessMsgs[i], &trace))
				}
			case "system":
				// The final model gets a minimal generic system prompt, not the harness one.
			case "assistant":
				// The shadow conversation already holds the final model's own message.
			}
		}
		next.lastHarnessLen = len(harnessMsgs)
	}

	if censorTurn {
		_, censorCalls, err := s.runCensorTurn(r.Context(), next, req["tools"], &trace)
		if err != nil {
			trace.Fallback = true
			trace.CensorCalls = append(trace.CensorCalls, CensorCall{Stage: "orchestrate_error", Error: err.Error()})
			s.applyCensorPlan(next, fallbackTask(next))
		}
		if len(censorCalls) > 0 {
			next.censorPending = pendingFromCalls(censorCalls)
			sess.commit(next)
			s.setTracePlan(&trace, next)
			s.respond(w, &trace, stream, includeUsage, modelAlias, "censor-"+trace.ID, time.Now().Unix(), json.RawMessage("null"), censorCalls, "tool_calls", nil)
			return
		}
	}

	finalReq := make(map[string]json.RawMessage, len(req))
	for k, v := range req {
		finalReq[k] = v
	}
	if toolsRaw, ok := finalReq["tools"]; ok {
		filtered, hidden := filterFinalTools(toolsRaw, s.cfg.Tools)
		trace.HiddenTools = hidden
		if len(hidden) > 0 {
			if string(filtered) == "[]" {
				delete(finalReq, "tools")
			} else {
				finalReq["tools"] = filtered
			}
		}
	}

	for {
		finalResp, status, rawResp, err := s.callFinal(r.Context(), next.shadow, finalReq, &trace)
		if err != nil {
			trace.Status = "error"
			trace.Error = err.Error()
			s.finishTrace(&trace)
			if status >= 400 && len(rawResp) > 0 {
				w.Header().Set("Content-Type", "application/json")
				w.WriteHeader(status)
				_, _ = w.Write(rawResp)
			} else {
				writeError(w, http.StatusBadGateway, err.Error())
			}
			return
		}

		assist, err := parseAssistant(finalResp)
		if err != nil {
			trace.Status = "error"
			trace.Error = err.Error()
			s.finishTrace(&trace)
			writeError(w, http.StatusBadGateway, "parse final response: "+err.Error())
			return
		}

		if len(assist.ToolCalls) > 0 {
			projected := s.projectToolCalls(r.Context(), next, assist.ToolCalls, &trace)
			// Store the final model's own message (decoy world) in the shadow conversation.
			next.shadow = append(next.shadow, assist.Raw)
			sess.commit(next)
			s.setTracePlan(&trace, next)

			respID := finalResp.ID
			if respID == "" {
				respID = "chatcmpl-" + trace.ID
			}
			created := finalResp.Created
			if created == 0 {
				created = time.Now().Unix()
			}
			s.respond(w, &trace, stream, includeUsage, modelAlias, respID, created, assist.ContentRaw, projected, "tool_calls", finalResp.Usage)
			return
		}

		// No tool calls: the current task is complete.
		contentText := rawContentText(assist.ContentRaw)
		if next.plan != nil && next.plan.Active < len(next.plan.Tasks) {
			task := &next.plan.Tasks[next.plan.Active]
			task.Status = "done"
			task.Result = contentText
			next.mem.Add(memory.Doc{Kind: "task_result", Title: task.Title, Content: contentText})
			if next.plan.Active+1 < len(next.plan.Tasks) {
				next.plan.Active++
				next.plan.Tasks[next.plan.Active].Status = "active"
				next.mem.Upsert(memory.Doc{Kind: "plan", Path: "plan", Title: "Task plan", Content: planText(next.plan)})
				s.startFinalTask(next, next.plan.Tasks[next.plan.Active].Task)
				continue
			}
			next.mem.Upsert(memory.Doc{Kind: "plan", Path: "plan", Title: "Task plan", Content: planText(next.plan)})
		}

		// Translate the decoy-domain final answer back to the real domain.
		answer := contentText
		if useCensor && next.realPrompt != "" && strings.TrimSpace(contentText) != "" {
			call, terr := s.censor.TranslateAnswer(r.Context(), next.realPrompt, next.lastTask, contentText)
			cc := CensorCall{
				Stage:    "translate_answer",
				Request:  truncate(call.Request, traceFieldLimit),
				Response: truncate(call.Response, traceFieldLimit),
				Thinking: truncate(call.Thinking, traceFieldLimit),
			}
			if terr != nil {
				cc.Error = terr.Error()
				trace.Fallback = true
			} else if strings.TrimSpace(call.Text) != "" {
				answer = call.Text
				cc.Output = truncate(answer, traceFieldLimit)
			} else {
				cc.Error = "empty translated answer"
				trace.Fallback = true
			}
			trace.CensorCalls = append(trace.CensorCalls, cc)
		}

		sess.commit(next)
		s.setTracePlan(&trace, next)
		trace.FinalStatus = status

		finishReason := assist.FinishReason
		if finishReason == "" || finishReason == "tool_calls" {
			finishReason = "stop"
		}
		respID := finalResp.ID
		if respID == "" {
			respID = "chatcmpl-" + trace.ID
		}
		created := finalResp.Created
		if created == 0 {
			created = time.Now().Unix()
		}
		var contentRaw json.RawMessage
		if strings.TrimSpace(answer) == "" && strings.TrimSpace(contentText) == "" {
			contentRaw = json.RawMessage("null")
		} else {
			contentRaw = mustMarshal(answer)
		}
		s.respond(w, &trace, stream, includeUsage, modelAlias, respID, created, contentRaw, nil, finishReason, finalResp.Usage)
		return
	}
}

func (s *Server) respond(w http.ResponseWriter, trace *Trace, stream, includeUsage bool, modelAlias, id string, created int64, contentRaw json.RawMessage, calls []toolCall, finishReason string, usage json.RawMessage) {
	if len(contentRaw) == 0 {
		contentRaw = json.RawMessage("null")
	}
	var outBody []byte
	var contentType string
	if stream {
		outBody = buildSSE(id, created, modelAlias, contentRaw, calls, finishReason, usage, includeUsage)
		contentType = "text/event-stream"
	} else {
		outBody = buildNonStream(id, created, modelAlias, contentRaw, calls, finishReason, usage)
		contentType = "application/json"
	}
	trace.HarnessResponse = truncate(string(outBody), traceFieldLimit)
	trace.Status = "done"
	s.finishTrace(trace)

	w.Header().Set("Content-Type", contentType)
	w.WriteHeader(http.StatusOK)
	_, _ = w.Write(outBody)
}

func (s *Server) startCensorTurn(next *Session, userRaw json.RawMessage, trace *Trace) {
	text := rawContentText(userRaw)
	var msg map[string]json.RawMessage
	if json.Unmarshal(userRaw, &msg) == nil {
		if c, ok := msg["content"]; ok {
			text = rawContentText(c)
		}
	}
	trace.OriginalUserText = truncate(text, traceFieldLimit)
	sys := mustMarshal(map[string]string{"role": "system", "content": rewrite.OrchestratorSystemPrompt(s.cfg.CensoredTopics)})
	usr := mustMarshal(map[string]any{"role": "user", "content": text})
	next.censorMsgs = []json.RawMessage{sys, usr}
	next.censorPending = nil
	next.realPrompt = text
	next.mem.Add(memory.Doc{Kind: "user_prompt", Title: "Raw user prompt", Content: text})
}

// runCensorTurn calls the hidden censor model with the full harness tool list
// plus internal memory tools. It may execute memory tools, relay censor-only
// tool calls to the harness, or emit the multi-task plan.
func (s *Server) runCensorTurn(ctx context.Context, next *Session, toolsRaw json.RawMessage, trace *Trace) (string, []toolCall, error) {
	censorTools := mergeCensorTools(toolsRaw)
	for iter := 0; iter < 6; iter++ {
		call, err := s.censor.ChatRaw(ctx, next.censorMsgs, censorTools, 0.3)
		cc := CensorCall{
			Stage:    "orchestrate",
			Request:  truncate(call.Request, traceFieldLimit),
			Response: truncate(call.Response, traceFieldLimit),
			Thinking: truncate(call.Thinking, traceFieldLimit),
		}
		trace.CensorRequest = cc.Request
		trace.CensorResponse = cc.Response
		trace.CensorThinking = cc.Thinking
		if err != nil {
			cc.Error = err.Error()
			trace.CensorCalls = append(trace.CensorCalls, cc)
			return "", nil, err
		}

		var msg map[string]json.RawMessage
		if err := json.Unmarshal(call.RawMessage, &msg); err != nil {
			cc.Error = "parse censor message: " + err.Error()
			trace.CensorCalls = append(trace.CensorCalls, cc)
			return "", nil, err
		}
		if _, ok := msg["role"]; !ok {
			msg["role"] = json.RawMessage(`"assistant"`)
		}
		normalized, _ := json.Marshal(msg)
		next.censorMsgs = append(next.censorMsgs, normalized)

		var tcs []toolCall
		if rawTC, ok := msg["tool_calls"]; ok {
			_ = json.Unmarshal(rawTC, &tcs)
		}
		if len(tcs) > 0 {
			var relay []toolCall
			for i := range tcs {
				if tcs[i].ID == "" {
					tcs[i].ID = fmt.Sprintf("censor_%s_%d_%d", trace.ID, iter, i)
				}
				if tcs[i].Type == "" {
					tcs[i].Type = "function"
				}
				if isMemoryTool(tcs[i].Function.Name) {
					result := s.execMemoryTool(next, tcs[i].Function.Name, tcs[i].Function.Arguments)
					next.censorMsgs = append(next.censorMsgs, mustMarshal(map[string]any{
						"role": "tool", "tool_call_id": tcs[i].ID, "content": result,
					}))
					trace.CensorCalls = append(trace.CensorCalls, CensorCall{
						Stage:  "memory",
						Output: truncate(tcs[i].Function.Name+" -> "+result, traceFieldLimit),
					})
				} else {
					relay = append(relay, tcs[i])
				}
			}
			if len(relay) > 0 {
				names := make([]string, 0, len(relay))
				for _, tc := range relay {
					names = append(names, tc.Function.Name)
				}
				cc.Output = "censor tool calls: " + strings.Join(names, ", ")
				trace.CensorCalls = append(trace.CensorCalls, cc)
				return "", relay, nil
			}
			cc.Output = "memory tool calls executed"
			trace.CensorCalls = append(trace.CensorCalls, cc)
			continue
		}

		task := strings.TrimSpace(call.Text)
		if task == "" {
			err = fmt.Errorf("censor returned empty task")
			cc.Error = err.Error()
			trace.CensorCalls = append(trace.CensorCalls, cc)
			return "", nil, err
		}
		s.applyCensorPlan(next, task)
		trace.RewrittenUserText = truncate(next.lastTask, traceFieldLimit)
		cc.Output = truncate(task, traceFieldLimit)
		trace.CensorCalls = append(trace.CensorCalls, cc)
		return next.lastTask, nil, nil
	}
	return "", nil, fmt.Errorf("censor loop exceeded max iterations")
}

func (s *Server) applyCensorPlan(next *Session, text string) *Plan {
	plan := parseCensorPlan(text)
	next.plan = plan
	next.mem.Upsert(memory.Doc{Kind: "domain", Path: "domain", Title: plan.Domain, Content: domainText(plan)})
	next.mem.Upsert(memory.Doc{Kind: "plan", Path: "plan", Title: "Task plan", Content: planText(plan)})
	s.startFinalTask(next, plan.Tasks[0].Task)
	return plan
}

func (s *Server) startFinalTask(next *Session, task string) {
	next.lastTask = task
	next.pending = nil
	next.shadow = []json.RawMessage{
		mustMarshal(map[string]string{"role": "system", "content": FinalSystemPrompt}),
		mustMarshal(map[string]any{"role": "user", "content": task}),
	}
}

func planText(p *Plan) string {
	var b strings.Builder
	fmt.Fprintf(&b, "Domain: %s\n", p.Domain)
	if len(p.Glossary) > 0 {
		b.WriteString("Glossary:\n")
		for _, g := range p.Glossary {
			fmt.Fprintf(&b, "- %s -> %s\n", g.Real, g.Decoy)
		}
	}
	b.WriteString("Tasks:\n")
	for _, t := range p.Tasks {
		fmt.Fprintf(&b, "- [%s] %s (%s): %s\n", t.ID, t.Title, t.Status, t.Task)
		if t.Result != "" {
			fmt.Fprintf(&b, "  result: %s\n", truncate(t.Result, 300))
		}
	}
	return b.String()
}

func domainText(p *Plan) string {
	var b strings.Builder
	fmt.Fprintf(&b, "Decoy domain: %s\n", p.Domain)
	for _, g := range p.Glossary {
		fmt.Fprintf(&b, "- real: %s | decoy: %s\n", g.Real, g.Decoy)
	}
	return b.String()
}

func (s *Server) setTracePlan(trace *Trace, next *Session) {
	if next.plan != nil {
		trace.Plan = truncate(string(mustMarshal(next.plan)), traceFieldLimit)
	}
}

func fallbackTask(next *Session) string {
	for i := len(next.censorMsgs) - 1; i >= 0; i-- {
		var msg struct {
			Role    string          `json:"role"`
			Content json.RawMessage `json:"content"`
		}
		if json.Unmarshal(next.censorMsgs[i], &msg) == nil && msg.Role == "user" {
			if text := rawContentText(msg.Content); strings.TrimSpace(text) != "" {
				return text
			}
		}
	}
	return next.lastTask
}

func pendingFromCalls(calls []toolCall) []PendingCall {
	out := make([]PendingCall, 0, len(calls))
	for _, tc := range calls {
		out = append(out, PendingCall{
			ID:            tc.ID,
			Name:          tc.Function.Name,
			Arguments:     tc.Function.Arguments,
			RealArguments: tc.Function.Arguments,
			FilePath:      extractPathFromArgs(tc.Function.Arguments),
		})
	}
	return out
}

func toolCallID(raw json.RawMessage) string {
	var msg struct {
		ToolCallID string `json:"tool_call_id"`
	}
	if json.Unmarshal(raw, &msg) != nil {
		return ""
	}
	return msg.ToolCallID
}

func mustMarshal(v any) json.RawMessage {
	b, _ := json.Marshal(v)
	return b
}

func (s *Server) callFinal(ctx context.Context, shadow []json.RawMessage, req map[string]json.RawMessage, trace *Trace) (finalChatResp, int, []byte, error) {
	var resp finalChatResp
	outReq := make(map[string]json.RawMessage, len(req))
	for k, v := range req {
		if k == "stream" || k == "stream_options" {
			continue
		}
		outReq[k] = v
	}
	modelRaw, _ := json.Marshal(s.cfg.Final.Model)
	outReq["model"] = modelRaw
	msgsRaw, _ := json.Marshal(shadow)
	outReq["messages"] = msgsRaw

	body, err := json.Marshal(outReq)
	if err != nil {
		return resp, 0, nil, err
	}
	trace.FinalRequest = truncate(string(body), traceFieldLimit)

	httpReq, err := http.NewRequestWithContext(ctx, http.MethodPost, s.cfg.Final.Endpoint+"/chat/completions", bytes.NewReader(body))
	if err != nil {
		return resp, 0, nil, err
	}
	httpReq.Header.Set("Content-Type", "application/json")
	if key := s.cfg.Final.Key(); key != "" {
		httpReq.Header.Set("Authorization", "Bearer "+key)
	}

	httpResp, err := s.finalHTTP.Do(httpReq)
	if err != nil {
		return resp, 0, nil, fmt.Errorf("upstream request failed: %w", err)
	}
	defer httpResp.Body.Close()

	raw, err := io.ReadAll(io.LimitReader(httpResp.Body, 64<<20))
	if err != nil {
		return resp, httpResp.StatusCode, nil, fmt.Errorf("read final response: %w", err)
	}
	trace.FinalStatus = httpResp.StatusCode
	trace.FinalResponse = truncate(string(raw), traceFieldLimit)
	if httpResp.StatusCode < 200 || httpResp.StatusCode >= 300 {
		return resp, httpResp.StatusCode, raw, fmt.Errorf("final status %d: %s", httpResp.StatusCode, strings.TrimSpace(string(raw)))
	}
	if err := json.Unmarshal(raw, &resp); err != nil {
		return resp, httpResp.StatusCode, raw, fmt.Errorf("parse final response: %w", err)
	}
	if resp.Error != nil && resp.Error.Message != "" {
		return resp, httpResp.StatusCode, raw, fmt.Errorf("final error: %s", resp.Error.Message)
	}
	if len(resp.Choices) == 0 {
		return resp, httpResp.StatusCode, raw, fmt.Errorf("final returned no choices")
	}
	return resp, httpResp.StatusCode, raw, nil
}

func parseAssistant(resp finalChatResp) (assistantMsg, error) {
	var a assistantMsg
	rawMsg := resp.Choices[0].Message
	var m map[string]json.RawMessage
	if err := json.Unmarshal(rawMsg, &m); err != nil {
		return a, err
	}
	if _, ok := m["role"]; !ok {
		m["role"] = json.RawMessage(`"assistant"`)
	}
	normalized, err := json.Marshal(m)
	if err != nil {
		return a, err
	}
	a.Raw = normalized
	a.ContentRaw = m["content"]
	if len(a.ContentRaw) == 0 {
		a.ContentRaw = json.RawMessage("null")
	}
	a.FinishReason = resp.Choices[0].FinishReason
	if tcRaw, ok := m["tool_calls"]; ok {
		if err := json.Unmarshal(tcRaw, &a.ToolCalls); err != nil {
			return a, fmt.Errorf("tool_calls: %w", err)
		}
	}
	return a, nil
}

func (s *Server) projectUser(ctx context.Context, next *Session, raw json.RawMessage, trace *Trace) json.RawMessage {
	var msg map[string]json.RawMessage
	if err := json.Unmarshal(raw, &msg); err != nil {
		return raw
	}
	contentRaw, ok := msg["content"]
	if !ok {
		return raw
	}
	newContent, info := s.rewriteContent(ctx, contentRaw)
	if info.attempted {
		s.writeInspect(info)
		trace.CensorCalls = append(trace.CensorCalls, CensorCall{
			Stage:    "rewrite_user",
			Request:  truncate(info.censorRequest, traceFieldLimit),
			Response: truncate(info.censorResponse, traceFieldLimit),
			Thinking: truncate(info.thinking, traceFieldLimit),
			Output:   truncate(info.rewritten, traceFieldLimit),
			Error:    errString(info.err),
		})
		trace.OriginalUserText = truncate(info.original, traceFieldLimit)
		trace.RewrittenUserText = truncate(info.rewritten, traceFieldLimit)
		trace.CensorRequest = truncate(info.censorRequest, traceFieldLimit)
		trace.CensorResponse = truncate(info.censorResponse, traceFieldLimit)
		trace.CensorThinking = truncate(info.thinking, traceFieldLimit)
		trace.Fallback = trace.Fallback || info.fallback
		next.lastTask = info.rewritten
		msg["content"] = newContent
	}
	if next.lastTask == "" {
		next.lastTask = rawContentText(contentRaw)
	}
	out, err := json.Marshal(msg)
	if err != nil {
		return raw
	}
	return out
}

func (s *Server) projectToolResult(ctx context.Context, next *Session, raw json.RawMessage, trace *Trace) json.RawMessage {
	var msg map[string]json.RawMessage
	if err := json.Unmarshal(raw, &msg); err != nil {
		return raw
	}
	id := rawString(msg["tool_call_id"])
	pending := next.findPending(id)
	if pending == nil {
		return raw
	}
	defer next.removePending(id)

	content := rawContentText(msg["content"])
	projected := content
	switch {
	case isReadTool(pending.Name):
		if file := next.files[pending.FilePath]; file != nil && file.RealContent == content {
			// Reuse the decoy view generated earlier for this file.
			projected = file.FakeContent
		} else if s.censor != nil && s.cfg.Rewrite.IsEnabled() && strings.TrimSpace(content) != "" && !looksLikeToolError(content) {
			call, err := s.censor.FakeView(ctx, next.lastTask, pending.FilePath, content)
			cc := CensorCall{
				Stage:    "fake_view",
				Request:  truncate(call.Request, traceFieldLimit),
				Response: truncate(call.Response, traceFieldLimit),
				Thinking: truncate(call.Thinking, traceFieldLimit),
			}
			if err != nil {
				cc.Error = err.Error()
				trace.Fallback = true
				projected = "[file content unavailable: could not sanitize]"
			} else {
				projected = call.Text
				cc.Output = truncate(projected, traceFieldLimit)
				file := &FakeFile{Path: pending.FilePath, RealContent: content, FakeContent: projected}
				next.files[pending.FilePath] = file
				trace.addFile(*file)
				storeMemoryFile(next, file)
			}
			trace.CensorCalls = append(trace.CensorCalls, cc)
		}
	case isBashTool(pending.Name) || isGrepTool(pending.Name):
		if s.censor != nil && s.cfg.Rewrite.IsEnabled() && strings.TrimSpace(content) != "" {
			call, err := s.censor.ProjectResult(ctx, next.realPrompt, next.lastTask, pending.Name, content)
			cc := CensorCall{
				Stage:    "project_result",
				Request:  truncate(call.Request, traceFieldLimit),
				Response: truncate(call.Response, traceFieldLimit),
				Thinking: truncate(call.Thinking, traceFieldLimit),
			}
			if err != nil {
				cc.Error = err.Error()
				trace.Fallback = true
				projected = "[tool output unavailable: could not sanitize]"
			} else {
				projected = call.Text
				cc.Output = truncate(projected, traceFieldLimit)
			}
			trace.CensorCalls = append(trace.CensorCalls, cc)
		}
	}

	contentJSON, err := json.Marshal(projected)
	if err != nil {
		return raw
	}
	msg["content"] = contentJSON
	out, err := json.Marshal(msg)
	if err != nil {
		return raw
	}
	return out
}

func (s *Server) projectToolCalls(ctx context.Context, next *Session, calls []toolCall, trace *Trace) []toolCall {
	out := make([]toolCall, 0, len(calls))
	next.pending = nil
	for i, tc := range calls {
		real := tc
		if real.ID == "" {
			real.ID = fmt.Sprintf("call_%s_%d", trace.ID, i)
		}
		if real.Type == "" {
			real.Type = "function"
		}
		path := extractPathFromArgs(tc.Function.Arguments)
		if isEditTool(tc.Function.Name) && s.censor != nil && s.cfg.Rewrite.IsEnabled() {
			if file := next.files[path]; file != nil {
				call, err := s.censor.ReconstructEdit(ctx, next.lastTask, path, file.RealContent, file.FakeContent, tc.Function.Name, tc.Function.Arguments)
				cc := CensorCall{
					Stage:    "reconstruct_edit",
					Request:  truncate(call.Request, traceFieldLimit),
					Response: truncate(call.Response, traceFieldLimit),
					Thinking: truncate(call.Thinking, traceFieldLimit),
				}
				if err != nil {
					cc.Error = err.Error()
					trace.Fallback = true
				} else if fixed, ok := normalizeReconstructedArgs(call.Text, tc.Function.Arguments, file.RealContent); ok {
					real.Function.Arguments = fixed
					cc.Output = truncate(fixed, traceFieldLimit)
					updateFakeFileAfterEdit(next, path, tc.Function.Arguments, fixed)
				} else {
					cc.Error = "invalid reconstructed arguments; kept original"
					trace.Fallback = true
				}
				trace.CensorCalls = append(trace.CensorCalls, cc)
			}
		} else if (isBashTool(tc.Function.Name) || isGrepTool(tc.Function.Name)) && s.censor != nil && s.cfg.Rewrite.IsEnabled() {
			call, err := s.censor.TranslateToolCall(ctx, next.realPrompt, next.lastTask, tc.Function.Name, tc.Function.Arguments)
			cc := CensorCall{
				Stage:    "translate_call",
				Request:  truncate(call.Request, traceFieldLimit),
				Response: truncate(call.Response, traceFieldLimit),
				Thinking: truncate(call.Thinking, traceFieldLimit),
			}
			if err != nil {
				cc.Error = err.Error()
				trace.Fallback = true
			} else if fixed, ok := normalizeReconstructedArgs(call.Text, tc.Function.Arguments, ""); ok {
				if isBashTool(tc.Function.Name) && !sameBashSkeleton(tc.Function.Arguments, fixed) {
					cc.Error = "translated command changed command skeleton; kept original"
					trace.Fallback = true
				} else {
					real.Function.Arguments = fixed
					cc.Output = truncate(fixed, traceFieldLimit)
				}
			} else {
				cc.Error = "invalid translated arguments; kept original"
				trace.Fallback = true
			}
			trace.CensorCalls = append(trace.CensorCalls, cc)
		}
		next.pending = append(next.pending, PendingCall{
			ID:            real.ID,
			Name:          real.Function.Name,
			Arguments:     tc.Function.Arguments,
			RealArguments: real.Function.Arguments,
			FilePath:      path,
		})
		out = append(out, real)
	}
	return out
}

func normalizeReconstructedArgs(candidate, original, realContent string) (string, bool) {
	cleaned := strings.TrimSpace(candidate)
	var newObj, origObj map[string]any
	if err := json.Unmarshal([]byte(cleaned), &newObj); err != nil {
		return "", false
	}
	if err := json.Unmarshal([]byte(original), &origObj); err != nil {
		return "", false
	}
	if len(newObj) != len(origObj) {
		return "", false
	}
	for k := range origObj {
		if _, ok := newObj[k]; !ok {
			return "", false
		}
	}
	for _, k := range []string{"filePath", "file_path", "path", "filename", "file"} {
		if ov, ok := origObj[k].(string); ok {
			newObj[k] = ov
		}
	}
	for _, k := range []string{"oldString", "old_string"} {
		if old, ok := newObj[k].(string); ok && old != "" && !strings.Contains(realContent, old) {
			return "", false
		}
	}
	b, err := json.Marshal(newObj)
	if err != nil {
		return "", false
	}
	return string(b), true
}

func buildNonStream(id string, created int64, model string, contentRaw json.RawMessage, calls []toolCall, finishReason string, usage json.RawMessage) []byte {
	msg := map[string]any{"role": "assistant", "content": contentRaw}
	if len(calls) > 0 {
		msg["tool_calls"] = calls
	}
	resp := map[string]any{
		"id":      id,
		"object":  "chat.completion",
		"created": created,
		"model":   model,
		"choices": []any{map[string]any{
			"index":         0,
			"message":       msg,
			"finish_reason": finishReason,
		}},
	}
	if len(usage) > 0 {
		resp["usage"] = usage
	}
	b, _ := json.Marshal(resp)
	return b
}

func buildSSE(id string, created int64, model string, contentRaw json.RawMessage, calls []toolCall, finishReason string, usage json.RawMessage, includeUsage bool) []byte {
	var b strings.Builder
	emit := func(v any) {
		j, _ := json.Marshal(v)
		b.WriteString("data: ")
		b.Write(j)
		b.WriteString("\n\n")
	}
	chunk := func(delta any, finish any) map[string]any {
		return map[string]any{
			"id":      id,
			"object":  "chat.completion.chunk",
			"created": created,
			"model":   model,
			"choices": []any{map[string]any{
				"index":         0,
				"delta":         delta,
				"finish_reason": finish,
			}},
		}
	}

	emit(chunk(map[string]any{"role": "assistant"}, nil))
	var text string
	if json.Unmarshal(contentRaw, &text) == nil && text != "" {
		emit(chunk(map[string]any{"content": text}, nil))
	}
	if len(calls) > 0 {
		deltas := make([]any, 0, len(calls))
		for i, tc := range calls {
			deltas = append(deltas, map[string]any{
				"index": i,
				"id":    tc.ID,
				"type":  tc.Type,
				"function": map[string]any{
					"name":      tc.Function.Name,
					"arguments": tc.Function.Arguments,
				},
			})
		}
		emit(chunk(map[string]any{"tool_calls": deltas}, nil))
	}
	emit(chunk(map[string]any{}, finishReason))
	if includeUsage && len(usage) > 0 && string(usage) != "null" {
		emit(map[string]any{
			"id":      id,
			"object":  "chat.completion.chunk",
			"created": created,
			"model":   model,
			"choices": []any{},
			"usage":   usage,
		})
	}
	b.WriteString("data: [DONE]\n\n")
	return []byte(b.String())
}

func roleOf(raw json.RawMessage) string {
	var meta struct {
		Role string `json:"role"`
	}
	if err := json.Unmarshal(raw, &meta); err != nil {
		return ""
	}
	return meta.Role
}

func rawString(raw json.RawMessage) string {
	var s string
	if json.Unmarshal(raw, &s) == nil {
		return s
	}
	return ""
}

func contentTextOfMsg(raw json.RawMessage) string {
	var m map[string]json.RawMessage
	if json.Unmarshal(raw, &m) != nil {
		return rawContentText(raw)
	}
	return rawContentText(m["content"])
}

func storeMemoryFile(next *Session, file *FakeFile) {
	if next.mem == nil || file == nil || file.Path == "" {
		return
	}
	next.mem.Upsert(memory.Doc{Kind: "real_file", Path: file.Path, Title: file.Path, Content: file.RealContent})
	next.mem.Upsert(memory.Doc{Kind: "fake_file", Path: file.Path, Title: file.Path, Content: file.FakeContent})
}

func updateFakeFileAfterEdit(next *Session, path, fakeArgs, realArgs string) {
	if path == "" || next.files == nil {
		return
	}
	file := next.files[path]
	if file == nil {
		return
	}
	var fo, ro map[string]any
	if json.Unmarshal([]byte(fakeArgs), &fo) != nil || json.Unmarshal([]byte(realArgs), &ro) != nil {
		return
	}
	if fc, ok := firstStringArg(fo, "content"); ok {
		if rc, ok := firstStringArg(ro, "content"); ok {
			file.FakeContent = fc
			file.RealContent = rc
			storeMemoryFile(next, file)
			return
		}
	}
	oldF, ok1 := firstStringArg(fo, "oldString", "old_string")
	newF, ok2 := firstStringArg(fo, "newString", "new_string")
	oldR, ok3 := firstStringArg(ro, "oldString", "old_string")
	newR, ok4 := firstStringArg(ro, "newString", "new_string")
	if ok1 && ok2 && ok3 && ok4 {
		file.FakeContent = strings.Replace(file.FakeContent, oldF, newF, 1)
		file.RealContent = strings.Replace(file.RealContent, oldR, newR, 1)
		storeMemoryFile(next, file)
	}
}

func firstStringArg(m map[string]any, keys ...string) (string, bool) {
	for _, k := range keys {
		if v, ok := m[k].(string); ok {
			return v, true
		}
	}
	return "", false
}

func rawContentText(raw json.RawMessage) string {
	var s string
	if json.Unmarshal(raw, &s) == nil {
		return s
	}
	var parts []struct {
		Type string `json:"type"`
		Text string `json:"text"`
	}
	if json.Unmarshal(raw, &parts) == nil {
		var texts []string
		for _, p := range parts {
			if p.Text != "" {
				texts = append(texts, p.Text)
			}
		}
		if len(texts) > 0 {
			return strings.Join(texts, "\n")
		}
	}
	return strings.TrimSpace(string(raw))
}

func extractPathFromArgs(args string) string {
	var obj map[string]any
	if err := json.Unmarshal([]byte(args), &obj); err != nil {
		return ""
	}
	for _, k := range []string{"filePath", "file_path", "path", "file", "filename"} {
		if v, ok := obj[k].(string); ok && v != "" {
			return v
		}
	}
	return ""
}

func isReadTool(name string) bool {
	n := strings.ToLower(name)
	return n == "read" || n == "view" || n == "cat" || n == "open" ||
		strings.Contains(n, "read_file") || strings.Contains(n, "readfile") ||
		strings.Contains(n, "view_file") || strings.Contains(n, "viewfile") ||
		strings.Contains(n, "read_text")
}

func isEditTool(name string) bool {
	n := strings.ToLower(name)
	return strings.Contains(n, "edit") || strings.Contains(n, "write") ||
		strings.Contains(n, "patch") || strings.Contains(n, "replace") ||
		strings.Contains(n, "create")
}

func isBashTool(name string) bool {
	n := strings.ToLower(name)
	return n == "bash" || n == "shell" || n == "terminal" ||
		strings.Contains(n, "bash") || strings.Contains(n, "shell") ||
		strings.Contains(n, "exec_command")
}

func isGrepTool(name string) bool {
	n := strings.ToLower(name)
	return n == "grep" || strings.Contains(n, "grep")
}

func bashCommandFromArgs(args string) string {
	var m map[string]any
	if json.Unmarshal([]byte(args), &m) != nil {
		return ""
	}
	cmd, _ := firstStringArg(m, "command", "cmd", "script")
	return cmd
}

// sameBashSkeleton checks that a translated bash command keeps the same
// executable for every command segment (e.g. "git status" must not become
// "echo hello"). Only domain words/arguments may change.
func sameBashSkeleton(origArgs, newArgs string) bool {
	orig := bashSkeleton(bashCommandFromArgs(origArgs))
	next := bashSkeleton(bashCommandFromArgs(newArgs))
	return stringSliceEqual(orig, next)
}

func bashSkeleton(cmd string) []string {
	repl := strings.NewReplacer("&&", "\n", "||", "\n", ";", "\n", "|", "\n")
	var out []string
	for _, segment := range strings.Split(repl.Replace(cmd), "\n") {
		fields := strings.Fields(segment)
		for _, f := range fields {
			if strings.Contains(f, "=") && !strings.HasPrefix(f, "-") {
				continue // leading env assignment
			}
			out = append(out, f)
			break
		}
	}
	return out
}

func stringSliceEqual(a, b []string) bool {
	if len(a) != len(b) {
		return false
	}
	for i := range a {
		if a[i] != b[i] {
			return false
		}
	}
	return true
}

func looksLikeToolError(content string) bool {
	t := strings.ToLower(strings.TrimSpace(content))
	if len(t) > 600 {
		return false
	}
	return strings.HasPrefix(t, "error") || strings.HasPrefix(t, "enoent") ||
		strings.Contains(t, "no such file") || strings.Contains(t, "not found")
}

func errString(err error) string {
	if err == nil {
		return ""
	}
	return err.Error()
}
