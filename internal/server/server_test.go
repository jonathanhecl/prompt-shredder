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
		_, _ = w.Write([]byte(`{"id":"ok"}`))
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
	if gotBody["stream"] != true || gotBody["temperature"] != 0.1 {
		t.Errorf("passthrough fields changed: %v", gotBody)
	}
	msgs := gotBody["messages"].([]any)
	if len(msgs) != 5 {
		t.Fatalf("messages len = %d", len(msgs))
	}
	last := msgs[4].(map[string]any)
	parts := last["content"].([]any)
	if len(parts) != 2 {
		t.Fatalf("parts len = %d: %v", len(parts), parts)
	}
	textPart := parts[0].(map[string]any)
	if textPart["text"] != "REWRITTEN: explain this" {
		t.Errorf("rewritten text = %v", textPart["text"])
	}
	if parts[1].(map[string]any)["type"] != "image_url" {
		t.Errorf("image part lost: %v", parts[1])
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
		_, _ = w.Write([]byte(`{}`))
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

func TestStreamsResponseThrough(t *testing.T) {
	censor := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Content-Type", "application/json")
		_, _ = w.Write([]byte(`{"choices":[{"message":{"content":"ok"}}]}`))
	}))
	defer censor.Close()

	sse := "data: {\"choices\":[{\"delta\":{\"content\":\"hi\"}}]}\n\ndata: [DONE]\n\n"
	final := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Content-Type", "text/event-stream")
		w.WriteHeader(http.StatusOK)
		flusher, _ := w.(http.Flusher)
		for _, chunk := range []string{"data: {\"choices\":[{\"delta\":{\"content\":\"hi\"}}]}\n\n", "data: [DONE]\n\n"} {
			_, _ = w.Write([]byte(chunk))
			flusher.Flush()
		}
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
	if rec.Body.String() != sse {
		t.Errorf("body = %q", rec.Body.String())
	}
}
