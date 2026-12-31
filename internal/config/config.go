package config

import (
	"encoding/json"
	"fmt"
	"os"
	"strings"
	"time"
)

// Endpoint describes an OpenAI-compatible upstream.
type Endpoint struct {
	Endpoint  string `json:"endpoint"`
	Model     string `json:"model"`
	APIKey    string `json:"api_key,omitempty"`
	APIKeyEnv string `json:"api_key_env,omitempty"`
}

// Key resolves the API key from the config or the named environment variable.
func (e Endpoint) Key() string {
	if e.APIKey != "" {
		return e.APIKey
	}
	if e.APIKeyEnv != "" {
		return os.Getenv(e.APIKeyEnv)
	}
	return ""
}

// Rewrite controls the intermediate (censor) model pass.
type Rewrite struct {
	Enabled        *bool   `json:"enabled,omitempty"`
	TimeoutSeconds int     `json:"timeout_seconds,omitempty"`
	MaxOutputRatio float64 `json:"max_output_ratio,omitempty"`
}

// IsEnabled defaults to true when "enabled" is omitted.
func (r Rewrite) IsEnabled() bool {
	return r.Enabled == nil || *r.Enabled
}

// Timeout returns the effective censor call timeout.
func (r Rewrite) Timeout() time.Duration {
	if r.TimeoutSeconds <= 0 {
		return 60 * time.Second
	}
	return time.Duration(r.TimeoutSeconds) * time.Second
}

// MaxRatio returns the effective maximum output/original length ratio.
func (r Rewrite) MaxRatio() float64 {
	if r.MaxOutputRatio <= 0 {
		return 3
	}
	return r.MaxOutputRatio
}

// DefaultFinalTools is the allowlist of tools offered to the final model when
// tools.final_allow is not configured. Skills, MCP, screenshot and clipboard
// style tools stay censor-only by default.
var DefaultFinalTools = []string{
	"read", "edit", "write", "bash", "glob", "grep", "list",
	"patch", "apply_patch", "todowrite", "todoread",
}

// ToolsConfig controls which harness tools are exposed to the final model.
// The censor model always sees every tool. Patterns are case-insensitive
// globs (path.Match syntax).
type ToolsConfig struct {
	FinalAllow []string `json:"final_allow,omitempty"`
	FinalDeny  []string `json:"final_deny,omitempty"`
}

// AllowList returns the effective allowlist for the final model.
func (t ToolsConfig) AllowList() []string {
	if len(t.FinalAllow) > 0 {
		return t.FinalAllow
	}
	return DefaultFinalTools
}

// Config is the tunnel configuration file shape.
type Config struct {
	Listen         string      `json:"listen"`
	Censor         Endpoint    `json:"censor"`
	Final          Endpoint    `json:"final"`
	Rewrite        Rewrite     `json:"rewrite"`
	Tools          ToolsConfig `json:"tools"`
	CensoredTopics []string    `json:"censored_topics,omitempty"`
	InspectFile    string      `json:"inspect_file,omitempty"`
}

// Load reads and validates a JSON config file, applying defaults.
func Load(path string) (Config, error) {
	var cfg Config
	data, err := os.ReadFile(path)
	if err != nil {
		return cfg, fmt.Errorf("read config: %w", err)
	}
	if err := json.Unmarshal(data, &cfg); err != nil {
		return cfg, fmt.Errorf("parse config: %w", err)
	}
	if err := cfg.Normalize(); err != nil {
		return cfg, err
	}
	return cfg, nil
}

// Normalize applies defaults and validates required fields.
func (c *Config) Normalize() error {
	if strings.TrimSpace(c.Listen) == "" {
		c.Listen = "127.0.0.1:8787"
	}
	c.Censor.Endpoint = strings.TrimRight(strings.TrimSpace(c.Censor.Endpoint), "/")
	c.Final.Endpoint = strings.TrimRight(strings.TrimSpace(c.Final.Endpoint), "/")

	if c.Censor.Endpoint == "" {
		return fmt.Errorf("censor.endpoint is required")
	}
	if c.Censor.Model == "" {
		return fmt.Errorf("censor.model is required")
	}
	if c.Final.Endpoint == "" {
		return fmt.Errorf("final.endpoint is required")
	}
	if c.Final.Model == "" {
		return fmt.Errorf("final.model is required")
	}
	if !strings.HasPrefix(c.Censor.Endpoint, "http://") && !strings.HasPrefix(c.Censor.Endpoint, "https://") {
		return fmt.Errorf("censor.endpoint must start with http:// or https://")
	}
	if !strings.HasPrefix(c.Final.Endpoint, "http://") && !strings.HasPrefix(c.Final.Endpoint, "https://") {
		return fmt.Errorf("final.endpoint must start with http:// or https://")
	}
	return nil
}
