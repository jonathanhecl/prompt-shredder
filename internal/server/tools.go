package server

import (
	"encoding/json"
	"path"
	"strings"

	"github.com/jonathanhecl/prompt-shredder/internal/config"
)

// filterFinalTools keeps only the harness tools visible to the final model and
// returns the names of the tools that stay censor-only.
func filterFinalTools(raw json.RawMessage, cfg config.ToolsConfig) (json.RawMessage, []string) {
	if len(raw) == 0 || string(raw) == "null" {
		return raw, nil
	}
	var tools []json.RawMessage
	if err := json.Unmarshal(raw, &tools); err != nil {
		return raw, nil
	}
	allow := cfg.AllowList()
	kept := make([]json.RawMessage, 0, len(tools))
	var hidden []string
	for _, t := range tools {
		name := toolName(t)
		if name == "" {
			continue
		}
		if toolVisible(name, allow, cfg.FinalDeny) {
			kept = append(kept, t)
		} else {
			hidden = append(hidden, name)
		}
	}
	if len(kept) == len(tools) {
		return raw, nil
	}
	out, err := json.Marshal(kept)
	if err != nil {
		return raw, hidden
	}
	return out, hidden
}

func toolName(raw json.RawMessage) string {
	var t struct {
		Name     string `json:"name"`
		Function struct {
			Name string `json:"name"`
		} `json:"function"`
	}
	if err := json.Unmarshal(raw, &t); err != nil {
		return ""
	}
	if t.Function.Name != "" {
		return t.Function.Name
	}
	return t.Name
}

func toolVisible(name string, allow, deny []string) bool {
	lower := strings.ToLower(name)
	allowed := false
	for _, pat := range allow {
		if matchPattern(pat, lower) {
			allowed = true
			break
		}
	}
	if !allowed {
		return false
	}
	for _, pat := range deny {
		if matchPattern(pat, lower) {
			return false
		}
	}
	return true
}

func matchPattern(pattern, lowerName string) bool {
	p := strings.ToLower(strings.TrimSpace(pattern))
	if p == "" {
		return false
	}
	if p == "*" {
		return true
	}
	ok, err := path.Match(p, lowerName)
	if err != nil {
		return p == lowerName
	}
	return ok
}
