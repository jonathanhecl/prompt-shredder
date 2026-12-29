package server

import (
	"crypto/rand"
	"encoding/hex"
	"sync"
	"time"
)

// CensorCall is one exchange with the intermediate (censor) model.
type CensorCall struct {
	Stage    string `json:"stage"`
	Request  string `json:"request,omitempty"`
	Response string `json:"response,omitempty"`
	Thinking string `json:"thinking,omitempty"`
	Output   string `json:"output,omitempty"`
	Error    string `json:"error,omitempty"`
}

// Trace is one full request round trip, exposed to the debug web UI.
type Trace struct {
	ID         string    `json:"id"`
	StartedAt  time.Time `json:"started_at"`
	DurationMS int64     `json:"duration_ms"`
	Status     string    `json:"status"` // in_progress | done | error
	Error      string    `json:"error,omitempty"`
	Stream     bool      `json:"stream"`
	Fallback   bool      `json:"fallback,omitempty"`
	SessionKey string    `json:"session_key,omitempty"`

	Model         string `json:"model"`
	FinalStatus   int    `json:"final_status,omitempty"`
	CensorEnabled bool   `json:"censor_enabled"`
	CensorModel   string `json:"censor_model,omitempty"`

	HarnessRequest    string       `json:"harness_request"`
	OriginalUserText  string       `json:"original_user_text"`
	CensorRequest     string       `json:"censor_request,omitempty"`
	CensorResponse    string       `json:"censor_response,omitempty"`
	CensorThinking    string       `json:"censor_thinking,omitempty"`
	CensorCalls       []CensorCall `json:"censor_calls,omitempty"`
	HiddenTools       []string     `json:"hidden_tools,omitempty"`
	RewrittenUserText string       `json:"rewritten_user_text,omitempty"`
	Plan              string       `json:"plan,omitempty"`
	Files             []FakeFile   `json:"files,omitempty"`
	FinalRequest      string       `json:"final_request,omitempty"`
	FinalResponse     string       `json:"final_response,omitempty"`
	HarnessResponse   string       `json:"harness_response,omitempty"`
}

func (t *Trace) addFile(f FakeFile) {
	for i := range t.Files {
		if t.Files[i].Path == f.Path {
			t.Files[i] = f
			return
		}
	}
	t.Files = append(t.Files, f)
}

func (t Trace) clone() Trace {
	t.CensorCalls = append([]CensorCall(nil), t.CensorCalls...)
	t.Files = append([]FakeFile(nil), t.Files...)
	t.HiddenTools = append([]string(nil), t.HiddenTools...)
	return t
}

// TraceSummary is the light list entry for the UI.
type TraceSummary struct {
	ID         string    `json:"id"`
	StartedAt  time.Time `json:"started_at"`
	DurationMS int64     `json:"duration_ms"`
	Status     string    `json:"status"`
	Stream     bool      `json:"stream"`
	Fallback   bool      `json:"fallback,omitempty"`
	Model      string    `json:"model"`
	Preview    string    `json:"preview"`
}

// TraceStore is a bounded in-memory ring of recent traces.
type TraceStore struct {
	mu    sync.Mutex
	max   int
	order []string
	byID  map[string]Trace
}

// NewTraceStore creates a store keeping at most max traces.
func NewTraceStore(max int) *TraceStore {
	if max <= 0 {
		max = 200
	}
	return &TraceStore{max: max, byID: make(map[string]Trace)}
}

// Put inserts or replaces a trace by ID.
func (s *TraceStore) Put(t Trace) {
	s.mu.Lock()
	defer s.mu.Unlock()
	if _, exists := s.byID[t.ID]; !exists {
		s.order = append(s.order, t.ID)
	}
	s.byID[t.ID] = t.clone()
	for len(s.order) > s.max {
		oldest := s.order[0]
		s.order = s.order[1:]
		delete(s.byID, oldest)
	}
}

// Get returns a copy of a trace.
func (s *TraceStore) Get(id string) (Trace, bool) {
	s.mu.Lock()
	defer s.mu.Unlock()
	t, ok := s.byID[id]
	if ok {
		t = t.clone()
	}
	return t, ok
}

// List returns summaries, newest first.
func (s *TraceStore) List() []TraceSummary {
	s.mu.Lock()
	defer s.mu.Unlock()
	out := make([]TraceSummary, 0, len(s.order))
	for i := len(s.order) - 1; i >= 0; i-- {
		t := s.byID[s.order[i]]
		preview := t.OriginalUserText
		if preview == "" {
			preview = t.HarnessRequest
		}
		out = append(out, TraceSummary{
			ID:         t.ID,
			StartedAt:  t.StartedAt,
			DurationMS: t.DurationMS,
			Status:     t.Status,
			Stream:     t.Stream,
			Fallback:   t.Fallback,
			Model:      t.Model,
			Preview:    truncate(preview, 120),
		})
	}
	return out
}

// Clear removes all traces.
func (s *TraceStore) Clear() {
	s.mu.Lock()
	defer s.mu.Unlock()
	s.order = nil
	s.byID = make(map[string]Trace)
}

func newTraceID() string {
	var b [8]byte
	if _, err := rand.Read(b[:]); err != nil {
		return time.Now().Format("20060102150405.000000000")
	}
	return hex.EncodeToString(b[:])
}
