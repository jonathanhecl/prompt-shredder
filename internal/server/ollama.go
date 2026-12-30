package server

import (
	"bytes"
	"encoding/json"
	"fmt"
	"net/http"
	"strings"
	"time"
)

// Ollama-compatible endpoints so clients that speak the native Ollama API
// (tags/show/chat) can use the tunnel as a fake Ollama server.

func (s *Server) exposedModelName() string {
	return s.cfg.Final.Model + " (shredder)"
}

func ollamaDetails() map[string]any {
	return map[string]any{
		"parent_model":       "",
		"format":             "gguf",
		"family":             "prompt-shredder",
		"families":           []string{"prompt-shredder"},
		"parameter_size":     "",
		"quantization_level": "",
	}
}

func (s *Server) handleOpenAIModels(w http.ResponseWriter, r *http.Request) {
	writeJSON(w, http.StatusOK, map[string]any{
		"object": "list",
		"data": []any{map[string]any{
			"id":       s.exposedModelName(),
			"object":   "model",
			"created":  time.Now().Unix(),
			"owned_by": "prompt-shredder",
		}},
	})
}

func (s *Server) handleOllamaTags(w http.ResponseWriter, r *http.Request) {
	name := s.exposedModelName()
	writeJSON(w, http.StatusOK, map[string]any{
		"models": []any{map[string]any{
			"name":        name,
			"model":       name,
			"modified_at": time.Now().Format(time.RFC3339Nano),
			"size":        0,
			"digest":      strings.Repeat("0", 64),
			"details":     ollamaDetails(),
		}},
	})
}

func (s *Server) handleOllamaShow(w http.ResponseWriter, r *http.Request) {
	writeJSON(w, http.StatusOK, map[string]any{
		"modelfile":    "# managed by prompt-shredder",
		"parameters":   "",
		"template":     "{{ .Prompt }}",
		"details":      ollamaDetails(),
		"model_info":   map[string]any{"general.architecture": "prompt-shredder", "general.name": s.cfg.Final.Model},
		"capabilities": []string{"completion", "tools"},
	})
}

func (s *Server) handleOllamaVersion(w http.ResponseWriter, r *http.Request) {
	writeJSON(w, http.StatusOK, map[string]string{"version": "0.0.0-shredder"})
}

func (s *Server) handleOllamaPS(w http.ResponseWriter, r *http.Request) {
	writeJSON(w, http.StatusOK, map[string]any{"models": []any{}})
}

type ollamaMessage struct {
	Role       string           `json:"role"`
	Content    string           `json:"content"`
	Images     []string         `json:"images,omitempty"`
	ToolCalls  []ollamaToolCall `json:"tool_calls,omitempty"`
	ToolCallID string           `json:"tool_call_id,omitempty"`
	Name       string           `json:"name,omitempty"`
}

type ollamaToolCall struct {
	ID       string `json:"id,omitempty"`
	Function struct {
		Name      string          `json:"name"`
		Arguments json.RawMessage `json:"arguments"`
	} `json:"function"`
}

type ollamaChatReq struct {
	Model    string          `json:"model"`
	Messages []ollamaMessage `json:"messages"`
	Stream   *bool           `json:"stream"`
	Tools    json.RawMessage `json:"tools,omitempty"`
	Options  map[string]any  `json:"options,omitempty"`
}

func (s *Server) handleOllamaChat(w http.ResponseWriter, r *http.Request) {
	body, err := readRequestBody(r)
	if err != nil {
		writeError(w, http.StatusBadRequest, err.Error())
		return
	}
	var oreq ollamaChatReq
	if err := json.Unmarshal(body, &oreq); err != nil {
		writeError(w, http.StatusBadRequest, "invalid Ollama chat body: "+err.Error())
		return
	}
	if len(oreq.Messages) == 0 {
		writeError(w, http.StatusBadRequest, "messages is required")
		return
	}

	openAIReq := map[string]any{
		"model":    s.cfg.Final.Model,
		"messages": ollamaToOpenAIMessages(oreq.Messages),
		"stream":   false,
	}
	if len(oreq.Tools) > 0 && string(oreq.Tools) != "null" && string(oreq.Tools) != "[]" {
		openAIReq["tools"] = oreq.Tools
	}
	copyOllamaOptions(openAIReq, oreq.Options)

	innerBody, err := json.Marshal(openAIReq)
	if err != nil {
		writeError(w, http.StatusInternalServerError, err.Error())
		return
	}
	rec := newCaptureWriter()
	innerReq, err := http.NewRequestWithContext(r.Context(), http.MethodPost, "/v1/chat/completions", bytes.NewReader(innerBody))
	if err != nil {
		writeError(w, http.StatusInternalServerError, err.Error())
		return
	}
	innerReq.Header.Set("Content-Type", "application/json")
	s.Handler().ServeHTTP(rec, innerReq)
	if rec.status != http.StatusOK {
		w.Header().Set("Content-Type", "application/json")
		w.WriteHeader(rec.status)
		_, _ = w.Write(rec.buf.Bytes())
		return
	}

	var oa finalChatResp
	if err := json.Unmarshal(rec.buf.Bytes(), &oa); err != nil || len(oa.Choices) == 0 {
		writeError(w, http.StatusBadGateway, "could not parse tunnel response")
		return
	}
	var msg struct {
		Content   json.RawMessage `json:"content"`
		ToolCalls []toolCall      `json:"tool_calls"`
	}
	if err := json.Unmarshal(oa.Choices[0].Message, &msg); err != nil {
		writeError(w, http.StatusBadGateway, "could not parse assistant message")
		return
	}
	content := rawContentText(msg.Content)
	ollamaCalls := make([]any, 0, len(msg.ToolCalls))
	for _, tc := range msg.ToolCalls {
		var args any = map[string]any{}
		if strings.TrimSpace(tc.Function.Arguments) != "" {
			if json.Unmarshal([]byte(tc.Function.Arguments), &args) != nil {
				args = tc.Function.Arguments
			}
		}
		ollamaCalls = append(ollamaCalls, map[string]any{
			"function": map[string]any{"name": tc.Function.Name, "arguments": args},
		})
	}
	message := map[string]any{"role": "assistant", "content": content}
	if len(ollamaCalls) > 0 {
		message["tool_calls"] = ollamaCalls
	}
	usage := ollamaUsage(oa.Usage)
	modelName := s.exposedModelName()
	stream := true
	if oreq.Stream != nil {
		stream = *oreq.Stream
	}

	if !stream {
		resp := map[string]any{
			"model":       modelName,
			"created_at":  time.Now().Format(time.RFC3339Nano),
			"message":     message,
			"done":        true,
			"done_reason": "stop",
		}
		for k, v := range usage {
			resp[k] = v
		}
		writeJSON(w, http.StatusOK, resp)
		return
	}

	w.Header().Set("Content-Type", "application/x-ndjson")
	w.WriteHeader(http.StatusOK)
	flusher, _ := w.(http.Flusher)
	emit := func(v any) {
		b, _ := json.Marshal(v)
		_, _ = w.Write(append(b, '\n'))
		if flusher != nil {
			flusher.Flush()
		}
	}
	emit(map[string]any{
		"model":      modelName,
		"created_at": time.Now().Format(time.RFC3339Nano),
		"message":    message,
		"done":       false,
	})
	finalChunk := map[string]any{
		"model":       modelName,
		"created_at":  time.Now().Format(time.RFC3339Nano),
		"message":     map[string]any{"role": "assistant", "content": ""},
		"done":        true,
		"done_reason": "stop",
	}
	for k, v := range usage {
		finalChunk[k] = v
	}
	emit(finalChunk)
}

func ollamaToOpenAIMessages(msgs []ollamaMessage) []any {
	out := make([]any, 0, len(msgs))
	var lastToolCallIDs []string
	for mi, m := range msgs {
		om := map[string]any{"role": m.Role}
		if len(m.Images) > 0 {
			parts := []any{}
			if strings.TrimSpace(m.Content) != "" {
				parts = append(parts, map[string]any{"type": "text", "text": m.Content})
			}
			for _, img := range m.Images {
				parts = append(parts, map[string]any{
					"type":      "image_url",
					"image_url": map[string]any{"url": "data:image/png;base64," + img},
				})
			}
			om["content"] = parts
		} else {
			om["content"] = m.Content
		}
		if m.Role == "assistant" && len(m.ToolCalls) > 0 {
			tcs := make([]any, 0, len(m.ToolCalls))
			lastToolCallIDs = lastToolCallIDs[:0]
			for ci, tc := range m.ToolCalls {
				id := tc.ID
				if id == "" {
					id = fmt.Sprintf("call_%d_%d", mi, ci)
				}
				lastToolCallIDs = append(lastToolCallIDs, id)
				args := "{}"
				if len(tc.Function.Arguments) > 0 {
					var s string
					if json.Unmarshal(tc.Function.Arguments, &s) == nil {
						args = s
					} else {
						args = string(tc.Function.Arguments)
					}
				}
				tcs = append(tcs, map[string]any{
					"id":   id,
					"type": "function",
					"function": map[string]any{
						"name":      tc.Function.Name,
						"arguments": args,
					},
				})
			}
			om["tool_calls"] = tcs
			if m.Content == "" {
				om["content"] = nil
			}
		}
		if m.Role == "tool" {
			id := m.ToolCallID
			if id == "" && len(lastToolCallIDs) > 0 {
				id = lastToolCallIDs[0]
				lastToolCallIDs = lastToolCallIDs[1:]
			}
			if id == "" {
				id = "call_tool"
			}
			om["tool_call_id"] = id
		}
		out = append(out, om)
	}
	return out
}

func copyOllamaOptions(dst map[string]any, options map[string]any) {
	for _, k := range []string{"temperature", "top_p", "seed", "presence_penalty", "frequency_penalty"} {
		if v, ok := options[k]; ok {
			dst[k] = v
		}
	}
	if v, ok := options["num_predict"]; ok {
		dst["max_tokens"] = v
	}
}

func ollamaUsage(raw json.RawMessage) map[string]any {
	if len(raw) == 0 || string(raw) == "null" {
		return nil
	}
	var u struct {
		PromptTokens     int `json:"prompt_tokens"`
		CompletionTokens int `json:"completion_tokens"`
		TotalTokens      int `json:"total_tokens"`
	}
	if json.Unmarshal(raw, &u) != nil {
		return nil
	}
	out := map[string]any{}
	if u.PromptTokens > 0 {
		out["prompt_eval_count"] = u.PromptTokens
	}
	if u.CompletionTokens > 0 {
		out["eval_count"] = u.CompletionTokens
	}
	return out
}

type captureWriter struct {
	header http.Header
	status int
	buf    bytes.Buffer
}

func newCaptureWriter() *captureWriter {
	return &captureWriter{header: make(http.Header), status: http.StatusOK}
}

func (c *captureWriter) Header() http.Header         { return c.header }
func (c *captureWriter) WriteHeader(statusCode int)  { c.status = statusCode }
func (c *captureWriter) Write(p []byte) (int, error) { return c.buf.Write(p) }
