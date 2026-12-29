// Package memory implements the censor model's private, in-RAM text memory.
package memory

import (
	"fmt"
	"sort"
	"strings"
	"time"
	"unicode"
)

// Doc is one stored memory document.
type Doc struct {
	ID        string    `json:"id"`
	Kind      string    `json:"kind"`
	Path      string    `json:"path,omitempty"`
	Title     string    `json:"title,omitempty"`
	Content   string    `json:"content"`
	CreatedAt time.Time `json:"created_at"`
}

// Result is one search hit.
type Result struct {
	Doc     Doc
	Score   int
	Snippet string
}

// Store is a small in-memory document store with a token index.
type Store struct {
	nextID int
	docs   map[string]*Doc
	order  []string
	index  map[string]map[string]int
}

func New() *Store {
	return &Store{
		docs:  make(map[string]*Doc),
		index: make(map[string]map[string]int),
	}
}

func (s *Store) ensure() {
	if s.docs == nil {
		s.docs = make(map[string]*Doc)
	}
	if s.index == nil {
		s.index = make(map[string]map[string]int)
	}
}

// Add stores a new document and returns it with its assigned ID.
func (s *Store) Add(doc Doc) Doc {
	s.ensure()
	s.nextID++
	if doc.ID == "" {
		doc.ID = fmt.Sprintf("mem-%d", s.nextID)
	}
	if doc.CreatedAt.IsZero() {
		doc.CreatedAt = time.Now()
	}
	cp := doc
	s.docs[cp.ID] = &cp
	s.order = append(s.order, cp.ID)
	s.indexDoc(&cp)
	return cp
}

// Upsert replaces the document with the same kind+path when path is non-empty,
// otherwise adds a new document.
func (s *Store) Upsert(doc Doc) Doc {
	s.ensure()
	if doc.Path != "" {
		for _, id := range s.order {
			d := s.docs[id]
			if d != nil && d.Kind == doc.Kind && d.Path == doc.Path {
				s.unindexDoc(d)
				d.Title = doc.Title
				d.Content = doc.Content
				d.CreatedAt = time.Now()
				s.indexDoc(d)
				return *d
			}
		}
	}
	return s.Add(doc)
}

// Get returns a document by ID.
func (s *Store) Get(id string) (Doc, bool) {
	d, ok := s.docs[id]
	if !ok {
		return Doc{}, false
	}
	return *d, true
}

// Search returns documents matching the query tokens, best score first.
func (s *Store) Search(query string, limit int) []Result {
	s.ensure()
	if limit <= 0 {
		limit = 5
	}
	tokens := tokenize(query)
	if len(tokens) == 0 {
		docs := s.Recent(limit)
		out := make([]Result, 0, len(docs))
		for _, d := range docs {
			out = append(out, Result{Doc: d, Snippet: snippet(d.Content, "")})
		}
		return out
	}
	scores := make(map[string]int)
	for _, tok := range tokens {
		for id, count := range s.index[tok] {
			scores[id] += count
		}
	}
	type scored struct {
		id    string
		score int
	}
	list := make([]scored, 0, len(scores))
	for id, score := range scores {
		list = append(list, scored{id: id, score: score})
	}
	sort.Slice(list, func(i, j int) bool {
		if list[i].score != list[j].score {
			return list[i].score > list[j].score
		}
		di, dj := s.docs[list[i].id], s.docs[list[j].id]
		if di == nil || dj == nil {
			return false
		}
		return di.CreatedAt.After(dj.CreatedAt)
	})
	if len(list) > limit {
		list = list[:limit]
	}
	out := make([]Result, 0, len(list))
	for _, item := range list {
		d := s.docs[item.id]
		if d == nil {
			continue
		}
		out = append(out, Result{Doc: *d, Score: item.score, Snippet: snippet(d.Content, tokens[0])})
	}
	return out
}

// Recent returns the newest documents.
func (s *Store) Recent(limit int) []Doc {
	s.ensure()
	if limit <= 0 {
		limit = 10
	}
	out := make([]Doc, 0, limit)
	for i := len(s.order) - 1; i >= 0 && len(out) < limit; i-- {
		if d := s.docs[s.order[i]]; d != nil {
			out = append(out, *d)
		}
	}
	return out
}

// Clone returns an independent copy of the store.
func (s *Store) Clone() *Store {
	c := New()
	if s == nil {
		return c
	}
	c.nextID = s.nextID
	c.order = append([]string(nil), s.order...)
	for id, d := range s.docs {
		cp := *d
		c.docs[id] = &cp
		c.indexDoc(&cp)
	}
	return c
}

func (s *Store) indexDoc(d *Doc) {
	seen := tokenize(d.Title + " " + d.Path + " " + d.Content)
	counts := make(map[string]int)
	for _, tok := range seen {
		counts[tok]++
	}
	for tok, count := range counts {
		if s.index[tok] == nil {
			s.index[tok] = make(map[string]int)
		}
		s.index[tok][d.ID] = count
	}
}

func (s *Store) unindexDoc(d *Doc) {
	seen := tokenize(d.Title + " " + d.Path + " " + d.Content)
	done := make(map[string]bool)
	for _, tok := range seen {
		if done[tok] {
			continue
		}
		done[tok] = true
		if m := s.index[tok]; m != nil {
			delete(m, d.ID)
			if len(m) == 0 {
				delete(s.index, tok)
			}
		}
	}
}

func tokenize(text string) []string {
	fields := strings.FieldsFunc(strings.ToLower(text), func(r rune) bool {
		return !unicode.IsLetter(r) && !unicode.IsDigit(r)
	})
	out := make([]string, 0, len(fields))
	for _, f := range fields {
		if len([]rune(f)) >= 2 {
			out = append(out, f)
		}
	}
	return out
}

func snippet(content, token string) string {
	const maxLen = 160
	lower := strings.ToLower(content)
	pos := 0
	if token != "" {
		if idx := strings.Index(lower, strings.ToLower(token)); idx >= 0 {
			pos = idx
		}
	}
	start := pos - 60
	if start < 0 {
		start = 0
	}
	end := start + maxLen
	if end > len(content) {
		end = len(content)
	}
	if start > len(content) {
		start = len(content)
	}
	return strings.ReplaceAll(content[start:end], "\n", " ")
}
