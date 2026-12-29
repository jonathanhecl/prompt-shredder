package server

import (
	"encoding/json"
	"fmt"
	"strings"

	"github.com/jonathanhecl/prompt-shredder/internal/memory"
)

func memoryToolDefinitions() []json.RawMessage {
	defs := []map[string]any{
		{
			"type": "function",
			"function": map[string]any{
				"name":        "mem_search",
				"description": "Search the censor's private memory (hidden from the final model).",
				"parameters": map[string]any{
					"type": "object",
					"properties": map[string]any{
						"query": map[string]any{"type": "string"},
						"limit": map[string]any{"type": "integer"},
					},
					"required": []string{"query"},
				},
			},
		},
		{
			"type": "function",
			"function": map[string]any{
				"name":        "mem_read",
				"description": "Read a full document from the censor's private memory by ID.",
				"parameters": map[string]any{
					"type": "object",
					"properties": map[string]any{
						"id": map[string]any{"type": "string"},
					},
					"required": []string{"id"},
				},
			},
		},
		{
			"type": "function",
			"function": map[string]any{
				"name":        "mem_recent",
				"description": "List the most recent documents in the censor's private memory.",
				"parameters": map[string]any{
					"type": "object",
					"properties": map[string]any{
						"limit": map[string]any{"type": "integer"},
					},
				},
			},
		},
		{
			"type": "function",
			"function": map[string]any{
				"name":        "mem_note",
				"description": "Save a private note in the censor's memory.",
				"parameters": map[string]any{
					"type": "object",
					"properties": map[string]any{
						"title":   map[string]any{"type": "string"},
						"content": map[string]any{"type": "string"},
					},
					"required": []string{"content"},
				},
			},
		},
	}
	out := make([]json.RawMessage, 0, len(defs))
	for _, d := range defs {
		b, err := json.Marshal(d)
		if err == nil {
			out = append(out, b)
		}
	}
	return out
}

// mergeCensorTools appends the internal memory tools to the harness tool list
// for censor calls. The final model never receives these definitions.
func mergeCensorTools(harnessTools json.RawMessage) json.RawMessage {
	var tools []json.RawMessage
	if len(harnessTools) > 0 && string(harnessTools) != "null" {
		_ = json.Unmarshal(harnessTools, &tools)
	}
	tools = append(tools, memoryToolDefinitions()...)
	out, err := json.Marshal(tools)
	if err != nil {
		return harnessTools
	}
	return out
}

func isMemoryTool(name string) bool {
	return strings.HasPrefix(name, "mem_")
}

func (s *Server) execMemoryTool(next *Session, name, args string) string {
	switch name {
	case "mem_search":
		var a struct {
			Query string `json:"query"`
			Limit int    `json:"limit"`
		}
		_ = json.Unmarshal([]byte(args), &a)
		results := next.mem.Search(a.Query, a.Limit)
		if len(results) == 0 {
			return "No memory matches."
		}
		var b strings.Builder
		for _, r := range results {
			fmt.Fprintf(&b, "[%s] kind=%s path=%s title=%s\n%s\n\n", r.Doc.ID, r.Doc.Kind, r.Doc.Path, r.Doc.Title, r.Snippet)
		}
		return strings.TrimSpace(b.String())
	case "mem_read":
		var a struct {
			ID string `json:"id"`
		}
		_ = json.Unmarshal([]byte(args), &a)
		doc, ok := next.mem.Get(a.ID)
		if !ok {
			return "Memory document not found: " + a.ID
		}
		return fmt.Sprintf("[%s] kind=%s path=%s title=%s\n%s", doc.ID, doc.Kind, doc.Path, doc.Title, doc.Content)
	case "mem_recent":
		var a struct {
			Limit int `json:"limit"`
		}
		_ = json.Unmarshal([]byte(args), &a)
		docs := next.mem.Recent(a.Limit)
		if len(docs) == 0 {
			return "Memory is empty."
		}
		var b strings.Builder
		for _, d := range docs {
			fmt.Fprintf(&b, "[%s] kind=%s path=%s title=%s\n%s\n\n", d.ID, d.Kind, d.Path, d.Title, truncate(d.Content, 400))
		}
		return strings.TrimSpace(b.String())
	case "mem_note":
		var a struct {
			Title   string `json:"title"`
			Content string `json:"content"`
		}
		_ = json.Unmarshal([]byte(args), &a)
		if strings.TrimSpace(a.Content) == "" {
			return "mem_note error: content is required"
		}
		doc := next.mem.Add(memory.Doc{Kind: "note", Title: a.Title, Content: a.Content})
		return "Saved note as " + doc.ID
	default:
		return "Unknown memory tool: " + name
	}
}
