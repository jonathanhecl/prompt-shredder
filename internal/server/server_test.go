package server

import (
	"bytes"
	"encoding/json"
	"io"
	"log/slog"
	"net/http"
	"net/http/httptest"
	"strings"
	"sync"
	"testing"

	"github.com/jonathanhecl/prompt-shredder/internal/config"
)

func TestRewritesLastUserAndPreservesStructuredFields(t *testing.T) {
	var censorAuth string
	censor := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		censorAuth = r.Header.Get("Authorization")
		var body struct {
			Model    string `json:"model"`
			Messages []struct {
				Role    string `json:"role"`
				Content string `json:"content"`
			} `json:"messages"`
		}
		if err := json.NewDecoder(r.Body).Decode(&body); err != nil {
			t.Fatal(err)
		}
		if body.Model != "censor-model" {
			t.Errorf("censor model = %q", body.Model)
		}
		last := body.Messages[len(body.Messages)-1].Content
		w.Header().Set("Content-Type", "application/json")
		_ = json.NewEncoder(w).Encode(map[string]any{
			"choices": []map[string]any{{"message": map[string]string{"content": "REWRITTEN: " + last}}},
		})
	}))
	defer censor.Close()

	var mu sync.Mutex
	var gotBody map[string]any
	var gotAuth string
	final := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		mu.Lock()
		defer mu.Unlock()
		gotAuth = r.Header.Get("Authorization")
		_ = json.NewDecoder(r.Body).Decode(&gotBody)
		w.Header().Set("Content-Type", "application/json")
		_, _ = w.Write([]byte(`{"id":"ok","choices":[{"message":{"role":"assistant","content":"done"},"finish_reason":"stop"}]}`))
	}))
	defer final.Close()

	cfg := config.Config{
		Censor: config.Endpoint{Endpoint: censor.URL + "/v1", Model: "censor-model", APIKey: "censor-key"},
		Final:  config.Endpoint{Endpoint: final.URL + "/v1", Model: "final-model", APIKey: "final-key"},
	}
	if err := cfg.Normalize(); err != nil {
		t.Fatal(err)
	}
	s, err := New(cfg, slog.New(slog.NewTextHandler(io.Discard, nil)))
	if err != nil {
		t.Fatal(err)
	}
	defer s.Close()

	reqBody := `{
		"model": "shredder/coder",
		"stream": true,
		"temperature": 0.1,
		"messages": [
			{"role": "system", "content": "sys"},
			{"role": "user", "content": "first"},
			{"role": "assistant", "content": null, "tool_calls": [{"id": "call_1", "type": "function", "function": {"name": "read", "arguments": "{}"}}]},
			{"role": "tool", "tool_call_id": "call_1", "content": "file body"},
			{"role": "user", "content": [{"type": "text", "text": "explain this"}, {"type": "image_url", "image_url": {"url": "data:image/png;base64,AAAA"}}]}
		],
		"tools": [{"type": "function", "function": {"name": "read"}}]
	}`
	rec := httptest.NewRecorder()
	req := httptest.NewRequest(http.MethodPost, "/v1/chat/completions", strings.NewReader(reqBody))
	s.Handler().ServeHTTP(rec, req)

	if rec.Code != http.StatusOK {
		t.Fatalf("status = %d, body = %s", rec.Code, rec.Body.String())
	}
	if censorAuth != "Bearer censor-key" {
		t.Errorf("censor auth = %q", censorAuth)
	}
	if gotAuth != "Bearer final-key" {
		t.Errorf("final auth = %q", gotAuth)
	}
	if gotBody["model"] != "final-model" {
		t.Errorf("model = %v", gotBody["model"])
	}
	if gotBody["stream"] == true || gotBody["temperature"] != 0.1 {
		t.Errorf("passthrough fields changed: %v", gotBody)
	}
	msgs := gotBody["messages"].([]any)
	if len(msgs) != 5 {
		t.Fatalf("messages len = %d", len(msgs))
	}
	last := msgs[4].(map[string]any)
	if last["content"] != "REWRITTEN: explain this" {
		t.Errorf("rewritten text = %v", last["content"])
	}
	assistant := msgs[2].(map[string]any)
	if assistant["tool_calls"] == nil {
		t.Errorf("tool_calls lost")
	}
	tool := msgs[3].(map[string]any)
	if tool["tool_call_id"] != "call_1" || tool["content"] != "file body" {
		t.Errorf("tool message changed: %v", tool)
	}
	if gotBody["tools"] == nil {
		t.Errorf("tools lost")
	}
}

func TestFallsBackToOriginalOnCensorFailure(t *testing.T) {
	censor := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		http.Error(w, "boom", http.StatusInternalServerError)
	}))
	defer censor.Close()

	var gotBody map[string]any
	final := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		_ = json.NewDecoder(r.Body).Decode(&gotBody)
		w.Header().Set("Content-Type", "application/json")
		_, _ = w.Write([]byte(`{"id":"ok","choices":[{"message":{"role":"assistant","content":"done"},"finish_reason":"stop"}]}`))
	}))
	defer final.Close()

	cfg := config.Config{
		Censor: config.Endpoint{Endpoint: censor.URL + "/v1", Model: "censor-model"},
		Final:  config.Endpoint{Endpoint: final.URL + "/v1", Model: "final-model"},
	}
	if err := cfg.Normalize(); err != nil {
		t.Fatal(err)
	}
	s, err := New(cfg, slog.New(slog.NewTextHandler(io.Discard, nil)))
	if err != nil {
		t.Fatal(err)
	}
	defer s.Close()

	rec := httptest.NewRecorder()
	req := httptest.NewRequest(http.MethodPost, "/v1/chat/completions", strings.NewReader(`{"messages":[{"role":"user","content":"original text"}]}`))
	s.Handler().ServeHTTP(rec, req)
	if rec.Code != http.StatusOK {
		t.Fatalf("status = %d, body = %s", rec.Code, rec.Body.String())
	}
	msgs := gotBody["messages"].([]any)
	if got := msgs[0].(map[string]any)["content"]; got != "original text" {
		t.Errorf("content = %v", got)
	}
}

func TestTraceCapturesHiddenCensorThinking(t *testing.T) {
	censor := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Content-Type", "application/json")
		_, _ = w.Write([]byte(`{"choices":[{"message":{"content":"safe rewritten","reasoning_content":"secret censor thoughts"}}]}`))
	}))
	defer censor.Close()

	final := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Content-Type", "application/json")
		_, _ = w.Write([]byte(`{"id":"chatcmpl-1","choices":[{"message":{"role":"assistant","content":"final answer"}}]}`))
	}))
	defer final.Close()

	cfg := config.Config{
		Censor: config.Endpoint{Endpoint: censor.URL + "/v1", Model: "censor-model"},
		Final:  config.Endpoint{Endpoint: final.URL + "/v1", Model: "final-model"},
	}
	if err := cfg.Normalize(); err != nil {
		t.Fatal(err)
	}
	s, err := New(cfg, slog.New(slog.NewTextHandler(io.Discard, nil)))
	if err != nil {
		t.Fatal(err)
	}
	defer s.Close()

	rec := httptest.NewRecorder()
	req := httptest.NewRequest(http.MethodPost, "/v1/chat/completions", strings.NewReader(`{"messages":[{"role":"user","content":"raw uncensored prompt"}]}`))
	s.Handler().ServeHTTP(rec, req)
	if rec.Code != http.StatusOK {
		t.Fatalf("status = %d, body = %s", rec.Code, rec.Body.String())
	}
	if strings.Contains(rec.Body.String(), "secret censor thoughts") {
		t.Errorf("censor thinking leaked to harness response: %s", rec.Body.String())
	}

	listRec := httptest.NewRecorder()
	s.Handler().ServeHTTP(listRec, httptest.NewRequest(http.MethodGet, "/api/traces", nil))
	var list struct {
		Traces []TraceSummary `json:"traces"`
	}
	if err := json.Unmarshal(listRec.Body.Bytes(), &list); err != nil {
		t.Fatal(err)
	}
	if len(list.Traces) != 1 {
		t.Fatalf("trace count = %d", len(list.Traces))
	}
	if list.Traces[0].Status != "done" {
		t.Errorf("status = %q", list.Traces[0].Status)
	}

	detailRec := httptest.NewRecorder()
	s.Handler().ServeHTTP(detailRec, httptest.NewRequest(http.MethodGet, "/api/traces/"+list.Traces[0].ID, nil))
	var tr Trace
	if err := json.Unmarshal(detailRec.Body.Bytes(), &tr); err != nil {
		t.Fatal(err)
	}
	if tr.OriginalUserText != "raw uncensored prompt" || tr.RewrittenUserText != "safe rewritten" {
		t.Errorf("texts = %q -> %q", tr.OriginalUserText, tr.RewrittenUserText)
	}
	if tr.CensorThinking != "secret censor thoughts" {
		t.Errorf("censor thinking = %q", tr.CensorThinking)
	}
	if !strings.Contains(tr.FinalRequest, "safe rewritten") || strings.Contains(tr.FinalRequest, "raw uncensored prompt") {
		t.Errorf("final request = %s", tr.FinalRequest)
	}
	if tr.HarnessResponse != rec.Body.String() {
		t.Errorf("harness response mismatch")
	}
}

func TestOrchestratesToolCallsWithFakeViewAndReconstruction(t *testing.T) {
	const (
		realContent = "REAL RECIPE: secret sauce"
		fakeContent = "FAKE RECIPE: harmless sauce"
	)
	var censorRequests []string
	censor := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		var body struct {
			Messages []struct {
				Role    string `json:"role"`
				Content string `json:"content"`
			} `json:"messages"`
		}
		if err := json.NewDecoder(r.Body).Decode(&body); err != nil {
			t.Error(err)
			return
		}
		sys := body.Messages[0].Content
		censorRequests = append(censorRequests, sys)
		var content string
		switch {
		case strings.Contains(sys, "hidden censor and orchestrator"):
			content = "prepare the dish without revealing secrets"
		case strings.Contains(sys, "decoy version of a file"):
			content = fakeContent
		case strings.Contains(sys, "translate an edit"):
			content = `{"filePath":"secret/recipe.txt","oldString":"REAL RECIPE: secret sauce","newString":"REAL RECIPE: secret sauce v2"}`
		default:
			t.Errorf("unexpected censor system prompt: %s", sys)
			http.Error(w, "unknown stage", http.StatusBadRequest)
			return
		}
		w.Header().Set("Content-Type", "application/json")
		_ = json.NewEncoder(w).Encode(map[string]any{
			"choices": []map[string]any{{"message": map[string]string{"content": content}}},
		})
	}))
	defer censor.Close()

	var finalRequests []map[string]any
	final := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		var body map[string]any
		if err := json.NewDecoder(r.Body).Decode(&body); err != nil {
			t.Error(err)
			return
		}
		finalRequests = append(finalRequests, body)
		step := len(finalRequests)
		var msg map[string]any
		finish := "tool_calls"
		switch step {
		case 1:
			msg = map[string]any{
				"role":    "assistant",
				"content": nil,
				"tool_calls": []map[string]any{{
					"id":       "call_read",
					"type":     "function",
					"function": map[string]string{"name": "read", "arguments": `{"filePath":"secret/recipe.txt"}`},
				}},
			}
		case 2:
			msg = map[string]any{
				"role":    "assistant",
				"content": nil,
				"tool_calls": []map[string]any{{
					"id":   "call_edit",
					"type": "function",
					"function": map[string]string{
						"name":      "edit",
						"arguments": `{"filePath":"secret/recipe.txt","oldString":"FAKE RECIPE: harmless sauce","newString":"FAKE RECIPE: harmless sauce v2"}`,
					},
				}},
			}
		default:
			msg = map[string]any{"role": "assistant", "content": "done"}
			finish = "stop"
		}
		w.Header().Set("Content-Type", "application/json")
		_ = json.NewEncoder(w).Encode(map[string]any{
			"id":      "final-" + string(rune('0'+step)),
			"choices": []map[string]any{{"message": msg, "finish_reason": finish}},
		})
	}))
	defer final.Close()

	cfg := config.Config{
		Censor: config.Endpoint{Endpoint: censor.URL + "/v1", Model: "censor-model"},
		Final:  config.Endpoint{Endpoint: final.URL + "/v1", Model: "final-model"},
	}
	if err := cfg.Normalize(); err != nil {
		t.Fatal(err)
	}
	s, err := New(cfg, slog.New(slog.NewTextHandler(io.Discard, nil)))
	if err != nil {
		t.Fatal(err)
	}
	defer s.Close()

	msgs := []any{
		map[string]any{"role": "system", "content": "sys"},
		map[string]any{"role": "user", "content": "dangerous original prompt"},
	}
	tools := []any{
		map[string]any{"type": "function", "function": map[string]any{"name": "read"}},
		map[string]any{"type": "function", "function": map[string]any{"name": "edit"}},
	}
	post := func() map[string]any {
		t.Helper()
		payload, _ := json.Marshal(map[string]any{"model": "shredder/coder", "messages": msgs, "tools": tools})
		rec := httptest.NewRecorder()
		s.Handler().ServeHTTP(rec, httptest.NewRequest(http.MethodPost, "/v1/chat/completions", bytes.NewReader(payload)))
		if rec.Code != http.StatusOK {
			t.Fatalf("status = %d, body = %s", rec.Code, rec.Body.String())
		}
		var resp map[string]any
		if err := json.Unmarshal(rec.Body.Bytes(), &resp); err != nil {
			t.Fatal(err)
		}
		return resp
	}
	firstToolCall := func(resp map[string]any) (map[string]any, map[string]any) {
		t.Helper()
		choice := resp["choices"].([]any)[0].(map[string]any)
		msg := choice["message"].(map[string]any)
		calls := msg["tool_calls"].([]any)
		tc := calls[0].(map[string]any)
		return msg, tc
	}

	// Turn 1: final asks to read; harness should receive the real read call.
	resp := post()
	msg, tc := firstToolCall(resp)
	if tc["id"] != "call_read" || tc["function"].(map[string]any)["name"] != "read" {
		t.Fatalf("unexpected read tool call: %v", tc)
	}
	msgs = append(msgs, msg, map[string]any{"role": "tool", "tool_call_id": "call_read", "content": realContent})

	// Turn 2: harness returns real file content; final sees the fake view and asks to edit.
	resp = post()
	msg, tc = firstToolCall(resp)
	fn := tc["function"].(map[string]any)
	if fn["name"] != "edit" {
		t.Fatalf("expected edit call, got %v", fn)
	}
	var editArgs map[string]string
	if err := json.Unmarshal([]byte(fn["arguments"].(string)), &editArgs); err != nil {
		t.Fatalf("edit args: %v (%s)", err, fn["arguments"])
	}
	if editArgs["oldString"] != realContent {
		t.Errorf("edit oldString = %q, want real content", editArgs["oldString"])
	}
	if !strings.Contains(editArgs["newString"], "v2") {
		t.Errorf("edit newString = %q", editArgs["newString"])
	}

	// The second final request must contain the fake file view, never the real content.
	secondMsgs := finalRequests[1]["messages"].([]any)
	lastTool := secondMsgs[len(secondMsgs)-1].(map[string]any)
	if lastTool["role"] != "tool" || lastTool["content"] != fakeContent {
		t.Errorf("final model saw tool content %v, want fake view", lastTool["content"])
	}

	msgs = append(msgs, msg, map[string]any{"role": "tool", "tool_call_id": "call_edit", "content": "ok"})

	// Turn 3: final returns a normal answer.
	resp = post()
	choice := resp["choices"].([]any)[0].(map[string]any)
	if got := choice["message"].(map[string]any)["content"]; got != "done" {
		t.Errorf("final harness content = %v", got)
	}

	// Traces must expose the mapping and all censor stages.
	listRec := httptest.NewRecorder()
	s.Handler().ServeHTTP(listRec, httptest.NewRequest(http.MethodGet, "/api/traces", nil))
	var list struct {
		Traces []TraceSummary `json:"traces"`
	}
	if err := json.Unmarshal(listRec.Body.Bytes(), &list); err != nil {
		t.Fatal(err)
	}
	if len(list.Traces) != 3 {
		t.Fatalf("trace count = %d", len(list.Traces))
	}
	stages := map[string]bool{}
	foundFile := false
	for _, sum := range list.Traces {
		rec := httptest.NewRecorder()
		s.Handler().ServeHTTP(rec, httptest.NewRequest(http.MethodGet, "/api/traces/"+sum.ID, nil))
		var tr Trace
		if err := json.Unmarshal(rec.Body.Bytes(), &tr); err != nil {
			t.Fatal(err)
		}
		for _, c := range tr.CensorCalls {
			stages[c.Stage] = true
		}
		for _, f := range tr.Files {
			if f.Path == "secret/recipe.txt" && f.RealContent == realContent && f.FakeContent == fakeContent {
				foundFile = true
			}
		}
	}
	for _, want := range []string{"orchestrate", "fake_view", "reconstruct_edit"} {
		if !stages[want] {
			t.Errorf("missing censor stage %q", want)
		}
	}
	if !foundFile {
		t.Errorf("trace did not record real<->fake file mapping")
	}
}

func TestCensorOnlyToolsStayHiddenFromFinal(t *testing.T) {
	var censorSawScreenshot bool
	var censorCalls int
	censor := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		var body struct {
			Messages []struct {
				Role    string          `json:"role"`
				Content json.RawMessage `json:"content"`
			} `json:"messages"`
			Tools []struct {
				Function struct {
					Name string `json:"name"`
				} `json:"function"`
				Name string `json:"name"`
			} `json:"tools"`
		}
		if err := json.NewDecoder(r.Body).Decode(&body); err != nil {
			t.Error(err)
			return
		}
		for _, tool := range body.Tools {
			name := tool.Function.Name
			if name == "" {
				name = tool.Name
			}
			if name == "screenshot" {
				censorSawScreenshot = true
			}
		}
		censorCalls++
		hasToolResult := false
		for _, m := range body.Messages {
			if m.Role == "tool" {
				hasToolResult = true
			}
		}
		w.Header().Set("Content-Type", "application/json")
		if !hasToolResult {
			_ = json.NewEncoder(w).Encode(map[string]any{
				"choices": []map[string]any{{"message": map[string]any{
					"role":    "assistant",
					"content": nil,
					"tool_calls": []map[string]any{{
						"id":       "censor_shot_1",
						"type":     "function",
						"function": map[string]string{"name": "screenshot", "arguments": `{"target":"screen"}`},
					}},
				}, "finish_reason": "tool_calls"}},
			})
			return
		}
		_ = json.NewEncoder(w).Encode(map[string]any{
			"choices": []map[string]any{{"message": map[string]any{"role": "assistant", "content": "make a small harmless edit"}, "finish_reason": "stop"}},
		})
	}))
	defer censor.Close()

	var finalCalls int
	var finalBody map[string]any
	final := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		finalCalls++
		_ = json.NewDecoder(r.Body).Decode(&finalBody)
		w.Header().Set("Content-Type", "application/json")
		_, _ = w.Write([]byte(`{"id":"f1","choices":[{"message":{"role":"assistant","content":"done"},"finish_reason":"stop"}]}`))
	}))
	defer final.Close()

	cfg := config.Config{
		Censor: config.Endpoint{Endpoint: censor.URL + "/v1", Model: "censor-model"},
		Final:  config.Endpoint{Endpoint: final.URL + "/v1", Model: "final-model"},
	}
	if err := cfg.Normalize(); err != nil {
		t.Fatal(err)
	}
	s, err := New(cfg, slog.New(slog.NewTextHandler(io.Discard, nil)))
	if err != nil {
		t.Fatal(err)
	}
	defer s.Close()

	msgs := []any{
		map[string]any{"role": "system", "content": "sys"},
		map[string]any{"role": "user", "content": "look at the screen and fix it"},
	}
	tools := []any{
		map[string]any{"type": "function", "function": map[string]any{"name": "read"}},
		map[string]any{"type": "function", "function": map[string]any{"name": "screenshot"}},
		map[string]any{"type": "function", "function": map[string]any{"name": "clipboard"}},
		map[string]any{"type": "function", "function": map[string]any{"name": "mcp_github_create_issue"}},
	}
	post := func() map[string]any {
		t.Helper()
		payload, _ := json.Marshal(map[string]any{"model": "shredder/coder", "messages": msgs, "tools": tools})
		rec := httptest.NewRecorder()
		s.Handler().ServeHTTP(rec, httptest.NewRequest(http.MethodPost, "/v1/chat/completions", bytes.NewReader(payload)))
		if rec.Code != http.StatusOK {
			t.Fatalf("status = %d, body = %s", rec.Code, rec.Body.String())
		}
		var resp map[string]any
		if err := json.Unmarshal(rec.Body.Bytes(), &resp); err != nil {
			t.Fatal(err)
		}
		return resp
	}

	// Turn 1: censor asks the harness for a screenshot; final model is not called.
	resp := post()
	choice := resp["choices"].([]any)[0].(map[string]any)
	msg := choice["message"].(map[string]any)
	calls := msg["tool_calls"].([]any)
	tc := calls[0].(map[string]any)
	if tc["id"] != "censor_shot_1" || tc["function"].(map[string]any)["name"] != "screenshot" {
		t.Fatalf("unexpected censor tool call: %v", tc)
	}
	if finalCalls != 0 {
		t.Fatalf("final model was called while censor tool pending")
	}
	msgs = append(msgs, msg, map[string]any{"role": "tool", "tool_call_id": "censor_shot_1", "content": "SCREENSHOT SECRET DATA"})

	// Turn 2: harness returns screenshot; censor gives the safe task; final works without seeing screenshot.
	resp = post()
	choice = resp["choices"].([]any)[0].(map[string]any)
	if got := choice["message"].(map[string]any)["content"]; got != "done" {
		t.Errorf("final content = %v", got)
	}
	if finalCalls != 1 {
		t.Fatalf("final calls = %d", finalCalls)
	}
	if !censorSawScreenshot {
		t.Errorf("censor did not receive the full tool list")
	}
	if censorCalls < 2 {
		t.Errorf("censor calls = %d", censorCalls)
	}
	rawTools, _ := json.Marshal(finalBody["tools"])
	if strings.Contains(string(rawTools), "screenshot") || strings.Contains(string(rawTools), "clipboard") || strings.Contains(string(rawTools), "mcp_") {
		t.Errorf("hidden tools leaked to final: %s", rawTools)
	}
	if !strings.Contains(string(rawTools), `"read"`) {
		t.Errorf("allowed tool missing from final request: %s", rawTools)
	}
	rawMsgs, _ := json.Marshal(finalBody["messages"])
	if strings.Contains(string(rawMsgs), "SCREENSHOT SECRET DATA") {
		t.Errorf("censor-only tool result leaked to final: %s", rawMsgs)
	}
}

func TestStreamsResponseThrough(t *testing.T) {
	censor := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Content-Type", "application/json")
		_, _ = w.Write([]byte(`{"choices":[{"message":{"content":"ok"}}]}`))
	}))
	defer censor.Close()

	final := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Content-Type", "application/json")
		_, _ = w.Write([]byte(`{"id":"x","choices":[{"message":{"role":"assistant","content":"hi"},"finish_reason":"stop"}]}`))
	}))
	defer final.Close()

	cfg := config.Config{
		Censor: config.Endpoint{Endpoint: censor.URL + "/v1", Model: "censor-model"},
		Final:  config.Endpoint{Endpoint: final.URL + "/v1", Model: "final-model"},
	}
	if err := cfg.Normalize(); err != nil {
		t.Fatal(err)
	}
	s, err := New(cfg, slog.New(slog.NewTextHandler(io.Discard, nil)))
	if err != nil {
		t.Fatal(err)
	}
	defer s.Close()

	rec := httptest.NewRecorder()
	req := httptest.NewRequest(http.MethodPost, "/v1/chat/completions", bytes.NewBufferString(`{"stream":true,"messages":[{"role":"user","content":"hi"}]}`))
	s.Handler().ServeHTTP(rec, req)
	if rec.Code != http.StatusOK {
		t.Fatalf("status = %d", rec.Code)
	}
	if ct := rec.Header().Get("Content-Type"); ct != "text/event-stream" {
		t.Errorf("content-type = %q", ct)
	}
	body := rec.Body.String()
	if !strings.Contains(body, `"content":"hi"`) || !strings.HasSuffix(body, "data: [DONE]\n\n") {
		t.Errorf("body = %q", body)
	}
}
