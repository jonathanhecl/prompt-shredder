package server

import (
	"bytes"
	"compress/gzip"
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"log/slog"
	"net/http"
	"os"
	"strings"
	"sync"
	"time"

	"github.com/jonathanhecl/prompt-shredder/internal/config"
	"github.com/jonathanhecl/prompt-shredder/internal/rewrite"
)

const maxRequestBody = 64 << 20

// Server is the HTTP tunnel between an OpenAI-compatible harness and the final model.
type Server struct {
	cfg       config.Config
	censor    *rewrite.Client
	finalHTTP *http.Client
	log       *slog.Logger

	inspectMu   sync.Mutex
	inspectFile *os.File
}

// New builds a server from a normalized config.
func New(cfg config.Config, logger *slog.Logger) (*Server, error) {
	if logger == nil {
		logger = slog.Default()
	}
	s := &Server{
		cfg:       cfg,
		log:       logger,
		finalHTTP: &http.Client{},
	}
	if cfg.Rewrite.IsEnabled() {
		s.censor = rewrite.New(cfg.Censor.Endpoint, cfg.Censor.Model, cfg.Censor.Key(), cfg.Rewrite.Timeout(), cfg.Rewrite.MaxRatio())
	}
	if cfg.InspectFile != "" {
		f, err := os.OpenFile(cfg.InspectFile, os.O_CREATE|os.O_APPEND|os.O_WRONLY, 0o600)
		if err != nil {
			return nil, fmt.Errorf("open inspect file: %w", err)
		}
		s.inspectFile = f
	}
	return s, nil
}

// Close releases optional resources.
func (s *Server) Close() error {
	if s.inspectFile != nil {
		return s.inspectFile.Close()
	}
	return nil
}

// Handler returns the HTTP routes.
func (s *Server) Handler() http.Handler {
	mux := http.NewServeMux()
	mux.HandleFunc("POST /v1/chat/completions", s.handleChat)
	mux.HandleFunc("POST /chat/completions", s.handleChat)
	mux.HandleFunc("GET /v1/models", s.handleModels)
	mux.HandleFunc("GET /models", s.handleModels)
	mux.HandleFunc("GET /healthz", func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Content-Type", "application/json")
		_, _ = w.Write([]byte(`{"status":"ok"}`))
	})
	return mux
}

func (s *Server) handleChat(w http.ResponseWriter, r *http.Request) {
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

	if msgsRaw, ok := req["messages"]; ok {
		newMsgs, err := s.rewriteMessages(r.Context(), msgsRaw)
		if err != nil {
			s.log.Warn("rewrite failed, forwarding original", "error", err)
		} else {
			req["messages"] = newMsgs
		}
	}

	modelRaw, err := json.Marshal(s.cfg.Final.Model)
	if err != nil {
		writeError(w, http.StatusInternalServerError, err.Error())
		return
	}
	req["model"] = modelRaw

	out, err := json.Marshal(req)
	if err != nil {
		writeError(w, http.StatusInternalServerError, err.Error())
		return
	}
	s.forward(w, r, http.MethodPost, "/chat/completions", out)
}

func (s *Server) handleModels(w http.ResponseWriter, r *http.Request) {
	s.forward(w, r, http.MethodGet, "/models", nil)
}

func (s *Server) forward(w http.ResponseWriter, r *http.Request, method, path string, body []byte) {
	var reader io.Reader
	if body != nil {
		reader = bytes.NewReader(body)
	}
	req, err := http.NewRequestWithContext(r.Context(), method, s.cfg.Final.Endpoint+path, reader)
	if err != nil {
		writeError(w, http.StatusBadGateway, err.Error())
		return
	}
	if body != nil {
		req.Header.Set("Content-Type", "application/json")
	}
	if key := s.cfg.Final.Key(); key != "" {
		req.Header.Set("Authorization", "Bearer "+key)
	}

	resp, err := s.finalHTTP.Do(req)
	if err != nil {
		s.log.Error("upstream request failed", "error", err)
		writeError(w, http.StatusBadGateway, "upstream request failed: "+err.Error())
		return
	}
	defer resp.Body.Close()
	copyResponse(w, resp)
}

func copyResponse(w http.ResponseWriter, resp *http.Response) {
	for _, h := range []string{"Content-Type", "Cache-Control"} {
		if v := resp.Header.Get(h); v != "" {
			w.Header().Set(h, v)
		}
	}
	w.WriteHeader(resp.StatusCode)
	flusher, _ := w.(http.Flusher)
	buf := make([]byte, 32*1024)
	for {
		n, err := resp.Body.Read(buf)
		if n > 0 {
			if _, werr := w.Write(buf[:n]); werr != nil {
				return
			}
			if flusher != nil {
				flusher.Flush()
			}
		}
		if err != nil {
			return
		}
	}
}

func (s *Server) rewriteMessages(ctx context.Context, raw json.RawMessage) (json.RawMessage, error) {
	var msgs []json.RawMessage
	if err := json.Unmarshal(raw, &msgs); err != nil {
		return raw, fmt.Errorf("messages is not an array: %w", err)
	}
	target := -1
	for i := len(msgs) - 1; i >= 0; i-- {
		var meta struct {
			Role string `json:"role"`
		}
		if err := json.Unmarshal(msgs[i], &meta); err == nil && meta.Role == "user" {
			target = i
			break
		}
	}
	if target < 0 {
		return raw, nil
	}

	var msg map[string]json.RawMessage
	if err := json.Unmarshal(msgs[target], &msg); err != nil {
		return raw, fmt.Errorf("parse user message: %w", err)
	}
	contentRaw, ok := msg["content"]
	if !ok {
		return raw, nil
	}

	newContent, info := s.rewriteContent(ctx, contentRaw)
	if !info.attempted {
		return raw, nil
	}
	s.writeInspect(info)

	msg["content"] = newContent
	newMsg, err := json.Marshal(msg)
	if err != nil {
		return raw, err
	}
	msgs[target] = newMsg
	out, err := json.Marshal(msgs)
	if err != nil {
		return raw, err
	}
	return out, nil
}

type rewriteInfo struct {
	attempted bool
	changed   bool
	fallback  bool
	original  string
	rewritten string
	err       error
}

func (s *Server) rewriteContent(ctx context.Context, contentRaw json.RawMessage) (json.RawMessage, rewriteInfo) {
	var text string
	if err := json.Unmarshal(contentRaw, &text); err == nil {
		raw, info := s.rewriteText(ctx, text, func(newText string) (json.RawMessage, error) {
			return json.Marshal(newText)
		})
		if info.fallback || !info.attempted {
			return contentRaw, info
		}
		return raw, info
	}

	var parts []json.RawMessage
	if err := json.Unmarshal(contentRaw, &parts); err != nil {
		return contentRaw, rewriteInfo{}
	}

	var textIdx []int
	var texts []string
	parsed := make([]map[string]json.RawMessage, len(parts))
	for i, p := range parts {
		var part map[string]json.RawMessage
		if err := json.Unmarshal(p, &part); err != nil {
			continue
		}
		parsed[i] = part
		var typ, t string
		_ = json.Unmarshal(part["type"], &typ)
		_ = json.Unmarshal(part["text"], &t)
		if typ == "text" && strings.TrimSpace(t) != "" {
			textIdx = append(textIdx, i)
			texts = append(texts, t)
		}
	}
	if len(textIdx) == 0 {
		return contentRaw, rewriteInfo{}
	}

	rewritten, info := s.rewriteText(ctx, strings.Join(texts, "\n\n"), func(newText string) (json.RawMessage, error) {
		return json.Marshal(newText)
	})
	if !info.attempted {
		return contentRaw, info
	}
	info.original = strings.Join(texts, "\n\n")
	if info.fallback {
		info.rewritten = info.original
		// Keep original parts untouched when the censor fails.
		return contentRaw, info
	}
	var newText string
	if err := json.Unmarshal(rewritten, &newText); err != nil {
		return contentRaw, info
	}
	info.rewritten = newText

	first := textIdx[0]
	textRaw, _ := json.Marshal(newText)
	parsed[first]["text"] = textRaw
	drop := make(map[int]bool, len(textIdx)-1)
	for _, idx := range textIdx[1:] {
		drop[idx] = true
	}
	outParts := make([]json.RawMessage, 0, len(parts))
	for i, p := range parts {
		if drop[i] {
			continue
		}
		if i == first {
			b, err := json.Marshal(parsed[first])
			if err != nil {
				return contentRaw, info
			}
			outParts = append(outParts, b)
			continue
		}
		outParts = append(outParts, p)
	}
	out, err := json.Marshal(outParts)
	if err != nil {
		return contentRaw, info
	}
	return out, info
}

func (s *Server) rewriteText(ctx context.Context, text string, build func(string) (json.RawMessage, error)) (json.RawMessage, rewriteInfo) {
	info := rewriteInfo{attempted: true, original: text}
	if strings.TrimSpace(text) == "" || !s.cfg.Rewrite.IsEnabled() || s.censor == nil {
		info.attempted = false
		return nil, info
	}
	newText, err := s.censor.Rewrite(ctx, text)
	if err != nil {
		info.fallback = true
		info.err = err
		info.rewritten = text
		return nil, info
	}
	if newText == text {
		info.rewritten = text
		raw, berr := build(text)
		if berr != nil {
			info.fallback = true
			info.err = berr
			return nil, info
		}
		return raw, info
	}
	info.changed = true
	info.rewritten = newText
	raw, berr := build(newText)
	if berr != nil {
		info.fallback = true
		info.err = berr
		info.rewritten = text
		return nil, info
	}
	return raw, info
}

type inspectEntry struct {
	Time      string `json:"time"`
	Changed   bool   `json:"changed"`
	Fallback  bool   `json:"fallback"`
	Error     string `json:"error,omitempty"`
	Original  string `json:"original"`
	Rewritten string `json:"rewritten"`
}

func (s *Server) writeInspect(info rewriteInfo) {
	if info.err != nil && !info.fallback {
		s.log.Warn("censor error", "error", info.err)
	}
	if info.fallback {
		s.log.Warn("censor failed, forwarding original", "error", info.err)
	}
	if s.inspectFile == nil {
		return
	}
	entry := inspectEntry{
		Time:      time.Now().Format(time.RFC3339),
		Changed:   info.changed,
		Fallback:  info.fallback,
		Original:  truncate(info.original, 64<<10),
		Rewritten: truncate(info.rewritten, 64<<10),
	}
	if info.err != nil {
		entry.Error = info.err.Error()
	}
	line, err := json.Marshal(entry)
	if err != nil {
		return
	}
	s.inspectMu.Lock()
	defer s.inspectMu.Unlock()
	_, _ = s.inspectFile.Write(append(line, '\n'))
}

func truncate(s string, max int) string {
	if len(s) <= max {
		return s
	}
	return s[:max] + "...(truncated)"
}

func readRequestBody(r *http.Request) ([]byte, error) {
	var reader io.Reader = io.LimitReader(r.Body, maxRequestBody+1)
	switch enc := strings.ToLower(strings.TrimSpace(r.Header.Get("Content-Encoding"))); enc {
	case "", "identity":
	case "gzip":
		gz, err := gzip.NewReader(reader)
		if err != nil {
			return nil, fmt.Errorf("invalid gzip body: %w", err)
		}
		defer gz.Close()
		reader = io.LimitReader(gz, maxRequestBody+1)
	default:
		return nil, fmt.Errorf("unsupported Content-Encoding %q: configure the harness to send plain JSON", enc)
	}
	body, err := io.ReadAll(reader)
	if err != nil {
		return nil, fmt.Errorf("read body: %w", err)
	}
	if len(body) > maxRequestBody {
		return nil, errors.New("request body too large")
	}
	return body, nil
}

func writeError(w http.ResponseWriter, status int, msg string) {
	w.Header().Set("Content-Type", "application/json")
	w.WriteHeader(status)
	_ = json.NewEncoder(w).Encode(map[string]any{
		"error": map[string]string{
			"message": msg,
			"type":    "prompt_shredder_error",
		},
	})
}
