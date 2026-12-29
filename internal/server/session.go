package server

import (
	"bytes"
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"net/http"
	"strings"
	"sync"
	"time"

	"github.com/jonathanhecl/prompt-shredder/internal/memory"
)

// FakeFile is the mapping between a real file and the decoy view shown to the final model.
type FakeFile struct {
	Path        string `json:"path"`
	RealContent string `json:"real_content"`
	FakeContent string `json:"fake_content"`
}

// PendingCall is a tool call already returned to the harness and awaiting its result.
type PendingCall struct {
	ID            string
	Name          string
	Arguments     string // arguments the final model emitted (decoy world)
	RealArguments string // arguments sent to the harness (real world)
	FilePath      string
}

// Session holds the shadow (decoy) conversation with the final model.
type Session struct {
	mu             sync.Mutex
	shadow         []json.RawMessage
	files          map[string]*FakeFile
	pending        []PendingCall
	censorMsgs     []json.RawMessage
	censorPending  []PendingCall
	realPrompt     string
	initialized    bool
	lastHarnessLen int
	lastTask       string
	mem            *memory.Store
	plan           *Plan
	updated        time.Time
}

func newSession() *Session {
	return &Session{files: make(map[string]*FakeFile), mem: memory.New(), updated: time.Now()}
}

// snapshot copies session state so a failed request can leave it untouched.
func (s *Session) snapshot() *Session {
	c := &Session{
		shadow:         append([]json.RawMessage(nil), s.shadow...),
		files:          make(map[string]*FakeFile, len(s.files)),
		pending:        append([]PendingCall(nil), s.pending...),
		censorMsgs:     append([]json.RawMessage(nil), s.censorMsgs...),
		censorPending:  append([]PendingCall(nil), s.censorPending...),
		realPrompt:     s.realPrompt,
		initialized:    s.initialized,
		lastHarnessLen: s.lastHarnessLen,
		lastTask:       s.lastTask,
		mem:            s.mem.Clone(),
		plan:           clonePlan(s.plan),
		updated:        s.updated,
	}
	for k, v := range s.files {
		f := *v
		c.files[k] = &f
	}
	return c
}

func (s *Session) commit(next *Session) {
	s.shadow = next.shadow
	s.files = next.files
	s.pending = next.pending
	s.censorMsgs = next.censorMsgs
	s.censorPending = next.censorPending
	s.realPrompt = next.realPrompt
	s.initialized = next.initialized
	s.lastHarnessLen = next.lastHarnessLen
	s.lastTask = next.lastTask
	if next.mem != nil {
		s.mem = next.mem
	}
	s.plan = next.plan
	s.updated = time.Now()
}

func (s *Session) findCensorPending(id string) *PendingCall {
	for i := range s.censorPending {
		if s.censorPending[i].ID == id {
			return &s.censorPending[i]
		}
	}
	return nil
}

func (s *Session) removeCensorPending(id string) {
	out := s.censorPending[:0]
	for _, p := range s.censorPending {
		if p.ID != id {
			out = append(out, p)
		}
	}
	s.censorPending = out
}

func (s *Session) findPending(id string) *PendingCall {
	for i := range s.pending {
		if s.pending[i].ID == id {
			return &s.pending[i]
		}
	}
	return nil
}

func (s *Session) removePending(id string) {
	out := s.pending[:0]
	for _, p := range s.pending {
		if p.ID != id {
			out = append(out, p)
		}
	}
	s.pending = out
}

// SessionStore keeps shadow sessions bounded in memory.
type SessionStore struct {
	mu    sync.Mutex
	max   int
	byKey map[string]*Session
}

func newSessionStore(max int) *SessionStore {
	if max <= 0 {
		max = 100
	}
	return &SessionStore{max: max, byKey: make(map[string]*Session)}
}

func (st *SessionStore) getOrCreate(key string) *Session {
	st.mu.Lock()
	defer st.mu.Unlock()
	if s, ok := st.byKey[key]; ok {
		return s
	}
	if len(st.byKey) >= st.max {
		var oldestKey string
		var oldest time.Time
		for k, s := range st.byKey {
			if oldestKey == "" || s.updated.Before(oldest) {
				oldestKey, oldest = k, s.updated
			}
		}
		if oldestKey != "" {
			delete(st.byKey, oldestKey)
		}
	}
	s := newSession()
	st.byKey[key] = s
	return s
}

// sessionKey identifies an OpenCode conversation using stable fields from the request.
func sessionKey(r *http.Request, req map[string]json.RawMessage, msgs []json.RawMessage) string {
	if v := strings.TrimSpace(r.Header.Get("X-Shredder-Session")); v != "" {
		return v
	}
	var buf bytes.Buffer
	for _, field := range []string{"prompt_cache_key", "user"} {
		if v, ok := req[field]; ok {
			buf.Write(v)
		}
	}
	// Prefix up to and including the first user message stays stable across a conversation.
	for _, m := range msgs {
		buf.Write(m)
		var meta struct {
			Role string `json:"role"`
		}
		if json.Unmarshal(m, &meta) == nil && meta.Role == "user" {
			break
		}
	}
	sum := sha256.Sum256(buf.Bytes())
	return hex.EncodeToString(sum[:8])
}
