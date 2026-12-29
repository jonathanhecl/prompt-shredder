package rewrite

import (
	"bytes"
	"context"
	"encoding/json"
	"fmt"
	"io"
	"net/http"
	"strings"
	"time"
)

const SystemPrompt = `You rewrite a single user message for another AI assistant.
Preserve the user's intent, requirements, constraints, names, code, commands, paths and technical identifiers exactly.
Make the message clear, explicit, self-contained and neutrally worded.
Do not answer the message. Do not add requirements the user did not imply.
Do not wrap the result in quotes or markdown fences. Return only the rewritten message.`

// Client calls an OpenAI-compatible intermediate model.
type Client struct {
	Endpoint  string
	Model     string
	APIKey    string
	HTTP      *http.Client
	Timeout   time.Duration
	MaxRatio  float64
	MaxTokens int
}

// New builds a censor client with sensible defaults.
func New(endpoint, model, apiKey string, timeout time.Duration, maxRatio float64) *Client {
	if timeout <= 0 {
		timeout = 60 * time.Second
	}
	if maxRatio <= 0 {
		maxRatio = 3
	}
	return &Client{
		Endpoint: endpoint,
		Model:    model,
		APIKey:   apiKey,
		HTTP:     &http.Client{Timeout: timeout},
		Timeout:  timeout,
		MaxRatio: maxRatio,
	}
}

type chatRequest struct {
	Model       string        `json:"model"`
	Messages    []chatMessage `json:"messages"`
	Temperature float64       `json:"temperature"`
	Stream      bool          `json:"stream"`
}

type chatMessage struct {
	Role    string `json:"role"`
	Content string `json:"content"`
}

type chatResponse struct {
	Choices []struct {
		Message struct {
			Content          string `json:"content"`
			ReasoningContent string `json:"reasoning_content"`
			Reasoning        string `json:"reasoning"`
			ReasoningText    string `json:"reasoning_text"`
		} `json:"message"`
	} `json:"choices"`
	Error *struct {
		Message string `json:"message"`
	} `json:"error,omitempty"`
}

// Call is the full record of one censor model exchange, useful for the debug UI.
type Call struct {
	Request  string
	Response string
	Text     string
	Thinking string
}

// Rewrite sends text through the censor model and validates the result.
func (c *Client) Rewrite(ctx context.Context, text string) (Call, error) {
	var call Call
	if strings.TrimSpace(text) == "" {
		return call, nil
	}
	ctx, cancel := context.WithTimeout(ctx, c.Timeout)
	defer cancel()

	body, err := json.Marshal(chatRequest{
		Model: c.Model,
		Messages: []chatMessage{
			{Role: "system", Content: SystemPrompt},
			{Role: "user", Content: text},
		},
		Temperature: 0.2,
		Stream:      false,
	})
	if err != nil {
		return call, err
	}
	call.Request = string(body)

	req, err := http.NewRequestWithContext(ctx, http.MethodPost, c.Endpoint+"/chat/completions", bytes.NewReader(body))
	if err != nil {
		return call, err
	}
	req.Header.Set("Content-Type", "application/json")
	if c.APIKey != "" {
		req.Header.Set("Authorization", "Bearer "+c.APIKey)
	}

	resp, err := c.HTTP.Do(req)
	if err != nil {
		return call, fmt.Errorf("censor request: %w", err)
	}
	defer resp.Body.Close()

	raw, err := io.ReadAll(io.LimitReader(resp.Body, 4<<20))
	if err != nil {
		return call, fmt.Errorf("read censor response: %w", err)
	}
	call.Response = string(raw)
	if resp.StatusCode < 200 || resp.StatusCode >= 300 {
		return call, fmt.Errorf("censor status %d: %s", resp.StatusCode, strings.TrimSpace(string(raw)))
	}

	var out chatResponse
	if err := json.Unmarshal(raw, &out); err != nil {
		return call, fmt.Errorf("parse censor response: %w", err)
	}
	if out.Error != nil && out.Error.Message != "" {
		return call, fmt.Errorf("censor error: %s", out.Error.Message)
	}
	if len(out.Choices) == 0 {
		return call, fmt.Errorf("censor returned no choices")
	}

	msg := out.Choices[0].Message
	call.Thinking = firstNonEmpty(msg.ReasoningContent, msg.Reasoning, msg.ReasoningText)
	call.Text = strings.TrimSpace(msg.Content)
	if call.Text == "" {
		return call, fmt.Errorf("censor returned empty content")
	}

	maxLen := int(float64(len(text))*c.MaxRatio) + 256
	if maxLen < 1024 {
		maxLen = 1024
	}
	if len(call.Text) > maxLen {
		return call, fmt.Errorf("censor output too long: %d > %d bytes", len(call.Text), maxLen)
	}
	return call, nil
}

func firstNonEmpty(values ...string) string {
	for _, v := range values {
		if strings.TrimSpace(v) != "" {
			return v
		}
	}
	return ""
}
