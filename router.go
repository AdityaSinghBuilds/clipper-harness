package main

import (
	"bufio"
	"bytes"
	"context"
	"encoding/json"
	"fmt"
	"io"
	"net"
	"net/http"
	"sort"
	"strings"
	"sync"
	"time"
)

type ModelTarget struct {
	Provider string
	Model    string
}

type ModelRouter struct {
	client   *http.Client
	mu       sync.Mutex
	lastCall map[string]time.Time
	cooldown map[string]time.Time
	override *ModelTarget
}

func NewModelRouter() *ModelRouter {
	tr := &http.Transport{
		DialContext: (&net.Dialer{
			Timeout:   15 * time.Second,
			KeepAlive: 30 * time.Second,
		}).DialContext,
		ResponseHeaderTimeout: 35 * time.Second,
	}
	return &ModelRouter{
		client:   &http.Client{Transport: tr},
		lastCall: map[string]time.Time{},
		cooldown: map[string]time.Time{},
	}
}

func (r *ModelRouter) SetOverride(spec string) {
	s := strings.TrimSpace(spec)
	r.mu.Lock()
	defer r.mu.Unlock()
	if s == "" {
		r.override = nil
		return
	}
	if strings.HasPrefix(s, "groq/") {
		r.override = &ModelTarget{Provider: "groq", Model: strings.TrimPrefix(s, "groq/")}
	} else if strings.HasPrefix(s, "gemini-") {
		r.override = &ModelTarget{Provider: "gemini", Model: s}
	} else {
		r.override = &ModelTarget{Provider: "nvidia", Model: s}
	}
}

func baseURL(provider string) string {
	switch provider {
	case "groq":
		return "https://api.groq.com/openai/v1"
	case "gemini":
		return "https://generativelanguage.googleapis.com/v1beta/openai"
	default:
		return "https://integrate.api.nvidia.com/v1"
	}
}

func keyNameFor(provider string) string {
	switch provider {
	case "groq":
		return "GROQ_API_KEY"
	case "gemini":
		return "GEMINI_API_KEY"
	default:
		return "NVIDIA_API_KEY"
	}
}

func (r *ModelRouter) pace(ctx context.Context, provider string) error {
	for {
		r.mu.Lock()
		until, hasCD := r.cooldown[provider]
		if hasCD && time.Now().Before(until) {
			wait := time.Until(until)
			r.mu.Unlock()
			if wait > 15*time.Second {
				return fmt.Errorf("%s in rate-limit cooldown", provider)
			}
			select {
			case <-time.After(wait):
			case <-ctx.Done():
				return ctx.Err()
			}
			continue
		}
		gap := 600 * time.Millisecond
		if provider == "nvidia" {
			gap = 1000 * time.Millisecond
		}
		if prev, ok := r.lastCall[provider]; ok {
			if el := time.Since(prev); el < gap {
				r.mu.Unlock()
				select {
				case <-time.After(gap - el):
				case <-ctx.Done():
					return ctx.Err()
				}
				continue
			}
		}
		r.lastCall[provider] = time.Now()
		r.mu.Unlock()
		return nil
	}
}

func (r *ModelRouter) targets() []ModelTarget {
	chain := []ModelTarget{
		{Provider: "nvidia", Model: "nvidia/nemotron-3.5-lightning-30b-a3b"},
		{Provider: "nvidia", Model: "nvidia/nemotron-3.5-super-vl-120b-a12b"},
		{Provider: "groq", Model: "openai/gpt-oss-120b"},
		{Provider: "gemini", Model: "gemini-3.5-flash"},
		{Provider: "gemini", Model: "gemini-3.5-flash-lite"},
	}
	r.mu.Lock()
	ov := r.override
	r.mu.Unlock()
	if ov == nil {
		return chain
	}
	out := []ModelTarget{*ov}
	for _, t := range chain {
		if t != *ov {
			out = append(out, t)
		}
	}
	return out
}

func (r *ModelRouter) ChatWithTools(messages []map[string]any, tools []map[string]any) (map[string]any, string, error) {
	return r.ChatWithToolsStream(context.Background(), messages, tools, nil)
}

func (r *ModelRouter) ChatWithToolsStream(ctx context.Context, messages []map[string]any, tools []map[string]any, onToken func(kind string, delta string)) (map[string]any, string, error) {
	keys := loadKeys()
	var errs []string

	for pass := 0; pass < 2; pass++ {
		if pass > 0 {
			select {
			case <-time.After(6 * time.Second):
			case <-ctx.Done():
				return nil, "", ctx.Err()
			}
			errs = nil
		}
		allRateLimited := true

		for _, t := range r.targets() {
			if ctx.Err() != nil {
				return nil, "", ctx.Err()
			}
			apiKey := keys[keyNameFor(t.Provider)]
			if apiKey == "" {
				continue
			}
			if err := r.pace(ctx, t.Provider); err != nil {
				errs = append(errs, err.Error())
				continue
			}

			payload := map[string]any{
				"model":       t.Model,
				"messages":    messages,
				"temperature": 0.2,
				"max_tokens":  4096,
				"stream":      true,
			}
			if len(tools) > 0 {
				payload["tools"] = tools
				payload["tool_choice"] = "auto"
			}
			b, _ := json.Marshal(payload)
			req, _ := http.NewRequestWithContext(ctx, "POST", baseURL(t.Provider)+"/chat/completions", bytes.NewReader(b))
			req.Header.Set("Authorization", "Bearer "+apiKey)
			req.Header.Set("Content-Type", "application/json")
			req.Header.Set("Accept", "text/event-stream")

			resp, err := r.client.Do(req)
			if err != nil {
				allRateLimited = false
				errs = append(errs, fmt.Sprintf("%s/%s: %v", t.Provider, t.Model, err))
				continue
			}

			if resp.StatusCode == 429 {
				_ = resp.Body.Close()
				r.mu.Lock()
				r.cooldown[t.Provider] = time.Now().Add(6 * time.Second)
				r.mu.Unlock()
				errs = append(errs, fmt.Sprintf("%s/%s: HTTP 429", t.Provider, t.Model))
				continue
			}
			allRateLimited = false
			if resp.StatusCode >= 400 {
				raw, _ := io.ReadAll(resp.Body)
				_ = resp.Body.Close()
				msg := string(raw)
				if len(msg) > 200 {
					msg = msg[:200]
				}
				errs = append(errs, fmt.Sprintf("%s/%s: HTTP %d %s", t.Provider, t.Model, resp.StatusCode, msg))
				continue
			}

			ctype := strings.ToLower(resp.Header.Get("Content-Type"))
			if strings.Contains(ctype, "application/json") {
				raw, _ := io.ReadAll(resp.Body)
				_ = resp.Body.Close()
				var parsed struct {
					Choices []struct {
						Message map[string]any `json:"message"`
					} `json:"choices"`
				}
				if err := json.Unmarshal(raw, &parsed); err != nil || len(parsed.Choices) == 0 {
					errs = append(errs, fmt.Sprintf("%s/%s: invalid JSON", t.Provider, t.Model))
					continue
				}
				m := parsed.Choices[0].Message
				if onToken != nil {
					if rc, _ := m["reasoning_content"].(string); rc != "" {
						onToken("thinking_delta", rc)
					} else if r2, _ := m["reasoning"].(string); r2 != "" {
						onToken("thinking_delta", r2)
					}
					if c, _ := m["content"].(string); c != "" {
						onToken("text_delta", c)
					}
				}
				return m, t.Provider + "/" + t.Model, nil
			}

			type tcAcc struct {
				id   string
				typ  string
				name string
				args strings.Builder
			}
			tcMap := map[int]*tcAcc{}
			var contentBuf, thinkBuf strings.Builder
			inThinkTag := false
			pendingTag := ""

			emitThink := func(s string) {
				if s == "" {
					return
				}
				thinkBuf.WriteString(s)
				if onToken != nil {
					onToken("thinking_delta", s)
				}
			}
			emitText := func(s string) {
				if s == "" {
					return
				}
				contentBuf.WriteString(s)
				if onToken != nil {
					onToken("text_delta", s)
				}
			}
			processContentChunk := func(chunk string) {
				s := pendingTag + chunk
				pendingTag = ""
				for s != "" {
					if inThinkTag {
						idx := strings.Index(s, "</think>")
						if idx >= 0 {
							emitThink(s[:idx])
							s = s[idx+8:]
							inThinkTag = false
							continue
						}
						if tail := partialTagPrefix(s, "</think>"); tail > 0 {
							emitThink(s[:len(s)-tail])
							pendingTag = s[len(s)-tail:]
							break
						}
						emitThink(s)
						break
					} else {
						idx := strings.Index(s, "<think>")
						if idx >= 0 {
							emitText(s[:idx])
							s = s[idx+7:]
							inThinkTag = true
							continue
						}
						if tail := partialTagPrefix(s, "<think>"); tail > 0 {
							emitText(s[:len(s)-tail])
							pendingTag = s[len(s)-tail:]
							break
						}
						emitText(s)
						break
					}
				}
			}

			sc := bufio.NewScanner(resp.Body)
			sc.Buffer(make([]byte, 64*1024), 4*1024*1024)
			sawEvent := false
			for sc.Scan() {
				line := strings.TrimSpace(sc.Text())
				if line == "" || !strings.HasPrefix(line, "data:") {
					continue
				}
				data := strings.TrimSpace(strings.TrimPrefix(line, "data:"))
				if data == "[DONE]" {
					sawEvent = true
					break
				}
				var chunk struct {
					Choices []struct {
						Delta struct {
							Content          string `json:"content"`
							ReasoningContent string `json:"reasoning_content"`
							Reasoning        string `json:"reasoning"`
							ToolCalls        []struct {
								Index    int    `json:"index"`
								ID       string `json:"id"`
								Type     string `json:"type"`
								Function struct {
									Name      string `json:"name"`
									Arguments string `json:"arguments"`
								} `json:"function"`
							} `json:"tool_calls"`
						} `json:"delta"`
						Message map[string]any `json:"message"`
					} `json:"choices"`
				}
				if json.Unmarshal([]byte(data), &chunk) != nil || len(chunk.Choices) == 0 {
					continue
				}
				sawEvent = true
				d := chunk.Choices[0].Delta
				if d.ReasoningContent != "" {
					emitThink(d.ReasoningContent)
				}
				if d.Reasoning != "" {
					emitThink(d.Reasoning)
				}
				if d.Content != "" {
					processContentChunk(d.Content)
				}
				for _, tc := range d.ToolCalls {
					acc, ok := tcMap[tc.Index]
					if !ok {
						acc = &tcAcc{typ: "function"}
						tcMap[tc.Index] = acc
					}
					if tc.ID != "" {
						acc.id = tc.ID
					}
					if tc.Type != "" {
						acc.typ = tc.Type
					}
					if tc.Function.Name != "" {
						acc.name += tc.Function.Name
					}
					if tc.Function.Arguments != "" {
						acc.args.WriteString(tc.Function.Arguments)
					}
				}
			}
			if pendingTag != "" {
				if inThinkTag {
					emitThink(pendingTag)
				} else {
					emitText(pendingTag)
				}
			}
			scanErr := sc.Err()
			_ = resp.Body.Close()

			if scanErr != nil && !sawEvent {
				errs = append(errs, fmt.Sprintf("%s/%s: stream error: %v", t.Provider, t.Model, scanErr))
				continue
			}
			if !sawEvent && len(tcMap) == 0 && contentBuf.Len() == 0 && thinkBuf.Len() == 0 {
				errs = append(errs, fmt.Sprintf("%s/%s: empty stream", t.Provider, t.Model))
				continue
			}
			if len(tcMap) == 0 && strings.TrimSpace(contentBuf.String()) == "" {
				errs = append(errs, fmt.Sprintf("%s/%s: empty content", t.Provider, t.Model))
				continue
			}

			msgOut := map[string]any{
				"role":    "assistant",
				"content": contentBuf.String(),
			}
			if thinkBuf.Len() > 0 {
				msgOut["reasoning_content"] = thinkBuf.String()
			}
			if len(tcMap) > 0 {
				var idxs []int
				for idx := range tcMap {
					idxs = append(idxs, idx)
				}
				sort.Ints(idxs)
				var tcs []any
				for idx, ti := range idxs {
					acc := tcMap[ti]
					id := acc.id
					if id == "" {
						id = fmt.Sprintf("call_%d", idx)
					}
					tcs = append(tcs, map[string]any{
						"id":   id,
						"type": acc.typ,
						"function": map[string]any{
							"name":      acc.name,
							"arguments": acc.args.String(),
						},
					})
				}
				msgOut["tool_calls"] = tcs
			}
			return msgOut, t.Provider + "/" + t.Model, nil
		}
		if !allRateLimited || len(errs) == 0 {
			break
		}
	}
	return nil, "", fmt.Errorf("all targets failed:\n%s", strings.Join(errs, "\n"))
}

func partialTagPrefix(s, tag string) int {
	maxCheck := min(len(s), len(tag)-1)
	for k := maxCheck; k >= 1; k-- {
		if strings.HasSuffix(s, tag[:k]) {
			return k
		}
	}
	return 0
}

func (r *ModelRouter) VisionChat(prompt string, imageB64 string) (string, string, error) {
	return r.VisionChatWithContext(context.Background(), prompt, imageB64)
}

func (r *ModelRouter) VisionChatWithContext(ctx context.Context, prompt string, imageB64 string) (string, string, error) {
	keys := loadKeys()
	targets := []ModelTarget{
		{Provider: "nvidia", Model: "nvidia/nemotron-3.5-super-vl-120b-a12b"},
		{Provider: "gemini", Model: "gemini-3.5-flash"},
		{Provider: "gemini", Model: "gemini-3.5-flash-lite"},
	}
	var errs []string
	var fallbackReasoning string
	for _, t := range targets {
		if ctx.Err() != nil {
			return "", "", ctx.Err()
		}
		apiKey := keys[keyNameFor(t.Provider)]
		if apiKey == "" {
			continue
		}
		_ = r.pace(ctx, t.Provider)
		payload := map[string]any{
			"model":       t.Model,
			"temperature": 0.1,
			"max_tokens":  4096,
			"messages": []map[string]any{
				{
					"role": "user",
					"content": []map[string]any{
						{"type": "text", "text": prompt},
						{"type": "image_url", "image_url": map[string]string{"url": "data:image/jpeg;base64," + imageB64}},
					},
				},
			},
		}
		b, _ := json.Marshal(payload)
		req, _ := http.NewRequestWithContext(ctx, "POST", baseURL(t.Provider)+"/chat/completions", bytes.NewReader(b))
		req.Header.Set("Authorization", "Bearer "+apiKey)
		req.Header.Set("Content-Type", "application/json")
		resp, err := r.client.Do(req)
		if err != nil {
			errs = append(errs, err.Error())
			continue
		}
		raw, _ := io.ReadAll(resp.Body)
		_ = resp.Body.Close()
		if resp.StatusCode >= 400 {
			errs = append(errs, fmt.Sprintf("%s HTTP %d", t.Provider, resp.StatusCode))
			continue
		}
		var parsed struct {
			Choices []struct {
				Message struct {
					Content          string `json:"content"`
					ReasoningContent string `json:"reasoning_content"`
				} `json:"message"`
			} `json:"choices"`
		}
		if json.Unmarshal(raw, &parsed) == nil && len(parsed.Choices) > 0 {
			txt := strings.TrimSpace(parsed.Choices[0].Message.Content)
			if txt != "" {
				return txt, t.Provider + "/" + t.Model, nil
			}
			rc := strings.TrimSpace(parsed.Choices[0].Message.ReasoningContent)
			if rc != "" && fallbackReasoning == "" {
				fallbackReasoning = rc
			}
			errs = append(errs, fmt.Sprintf("%s/%s: empty content", t.Provider, t.Model))
		}
	}
	if fallbackReasoning != "" {
		return fallbackReasoning, "reasoning-fallback", nil
	}
	return "", "", fmt.Errorf("%s", strings.Join(errs, "; "))
}

func (r *ModelRouter) DiscoverModels(provider string) map[string]any {
	keys := loadKeys()
	apiKey := keys[keyNameFor(provider)]
	if apiKey == "" {
		return map[string]any{"ok": false, "models": []string{}, "error": keyNameFor(provider) + " not set"}
	}
	req, _ := http.NewRequest("GET", baseURL(provider)+"/models", nil)
	req.Header.Set("Authorization", "Bearer "+apiKey)
	resp, err := r.client.Do(req)
	if err != nil {
		return map[string]any{"ok": false, "models": []string{}, "error": err.Error()}
	}
	defer resp.Body.Close()
	raw, _ := io.ReadAll(resp.Body)
	var body struct {
		Data []struct {
			ID string `json:"id"`
		} `json:"data"`
	}
	_ = json.Unmarshal(raw, &body)
	var models []string
	for _, m := range body.Data {
		models = append(models, strings.TrimPrefix(m.ID, "models/"))
	}
	return map[string]any{
		"ok":          resp.StatusCode < 400,
		"status_code": resp.StatusCode,
		"models":      models,
	}
}
