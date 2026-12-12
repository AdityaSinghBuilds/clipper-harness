package main

import (
	"context"
	_ "embed"
	"encoding/json"
	"fmt"
	"io"
	"net/http"
	"os"
	"os/exec"
	"path/filepath"
	"sort"
	"strings"
	"sync"
	"time"
)

//go:embed ui.html
var uiHTML []byte

type SessionMeta struct {
	ID        string           `json:"id"`
	Title     string           `json:"title"`
	UpdatedAt string           `json:"updated_at"`
	Cwd       string           `json:"cwd,omitempty"`
	MediaPath string           `json:"media_path,omitempty"`
	Messages  []map[string]any `json:"messages"`
	Timeline  []map[string]any `json:"timeline,omitempty"`
}

type ServerState struct {
	router   *ModelRouter
	mu       sync.Mutex
	sessions map[string]*AgentSession
	meta     map[string]*SessionMeta
	streams  map[string]chan StreamEvent
	cancels  map[string]context.CancelFunc
}

func NewServerState() *ServerState {
	return &ServerState{
		router:   NewModelRouter(),
		sessions: map[string]*AgentSession{},
		meta:     map[string]*SessionMeta{},
		streams:  map[string]chan StreamEvent{},
		cancels:  map[string]context.CancelFunc{},
	}
}

func saveSessionDisk(m *SessionMeta, sess *AgentSession) {
	var clean []map[string]any
	for _, msg := range sess.Messages {
		role, _ := msg["role"].(string)
		content, _ := msg["content"].(string)
		if (role == "user" || role == "assistant") && strings.TrimSpace(content) != "" {
			clean = append(clean, map[string]any{"role": role, "content": content})
		}
	}
	copyMeta := *m
	copyMeta.Cwd = sess.Cwd
	copyMeta.Messages = clean
	copyMeta.Timeline = sess.Timeline
	if b, err := json.MarshalIndent(copyMeta, "", "  "); err == nil {
		_ = os.WriteFile(filepath.Join(sessionsDir(), m.ID+".json"), b, 0644)
	}
}

func writeJSON(w http.ResponseWriter, code int, v any) {
	w.Header().Set("Content-Type", "application/json")
	w.WriteHeader(code)
	_ = json.NewEncoder(w).Encode(v)
}

func runChecks(router *ModelRouter) []map[string]any {
	var checks []map[string]any
	for _, bin := range []string{"ffmpeg", "ffprobe", "yt-dlp"} {
		p, err := exec.LookPath(bin)
		checks = append(checks, map[string]any{
			"name":   bin,
			"ok":     err == nil,
			"detail": func() string { if err == nil { return p }; return "Missing" }(),
		})
	}
	for _, prov := range []string{"groq", "gemini", "nvidia"} {
		r := router.DiscoverModels(prov)
		ok, _ := r["ok"].(bool)
		models, _ := r["models"].([]string)
		detail := fmt.Sprintf("%d models", len(models))
		if !ok {
			if e, has := r["error"].(string); has && e != "" {
				detail = e
			} else {
				detail = "Failed"
			}
		}
		checks = append(checks, map[string]any{
			"name":   "api:" + prov,
			"ok":     ok,
			"detail": detail,
		})
	}
	return checks
}

func (s *ServerState) Handler() http.Handler {
	mux := http.NewServeMux()

	mux.HandleFunc("/", func(w http.ResponseWriter, r *http.Request) {
		if r.URL.Path != "/" {
			http.NotFound(w, r)
			return
		}
		w.Header().Set("Content-Type", "text/html; charset=utf-8")
		_, _ = w.Write(uiHTML)
	})

	mux.HandleFunc("/api/sessions", func(w http.ResponseWriter, r *http.Request) {
		var items []SessionMeta
		if entries, err := os.ReadDir(sessionsDir()); err == nil {
			for _, e := range entries {
				if raw, err := os.ReadFile(filepath.Join(sessionsDir(), e.Name())); err == nil {
					var m SessionMeta
					if json.Unmarshal(raw, &m) == nil {
						items = append(items, m)
					}
				}
			}
		}
		sort.Slice(items, func(i, j int) bool { return items[i].UpdatedAt > items[j].UpdatedAt })
		if items == nil {
			items = []SessionMeta{}
		}
		writeJSON(w, 200, map[string]any{"sessions": items})
	})

	mux.HandleFunc("/api/sessions/new", func(w http.ResponseWriter, r *http.Request) {
		sid := time.Now().UTC().Format("20060102_150405_") + fmt.Sprintf("%06x", time.Now().UnixNano()&0xffffff)
		ws := filepath.Join(runsDir(), sid)
		_ = os.MkdirAll(ws, 0755)
		sess := NewAgentSession(ws, s.router)
		meta := &SessionMeta{
			ID:        sid,
			Title:     "New session",
			UpdatedAt: time.Now().UTC().Format(time.RFC3339),
			Cwd:       ws,
			Messages:  []map[string]any{},
			Timeline:  []map[string]any{},
		}
		saveSessionDisk(meta, sess)
		s.mu.Lock()
		s.sessions[sid] = sess
		s.meta[sid] = meta
		s.mu.Unlock()
		writeJSON(w, 200, meta)
	})

	mux.HandleFunc("/api/sessions/", func(w http.ResponseWriter, r *http.Request) {
		rest := strings.TrimPrefix(r.URL.Path, "/api/sessions/")
		parts := strings.Split(rest, "/")
		sid := parts[0]
		action := ""
		if len(parts) > 1 {
			action = parts[1]
		}

		if action == "" && r.Method == "GET" {
			raw, err := os.ReadFile(filepath.Join(sessionsDir(), sid+".json"))
			if err != nil {
				http.NotFound(w, r)
				return
			}
			var meta SessionMeta
			if err := json.Unmarshal(raw, &meta); err != nil {
				http.Error(w, err.Error(), 500)
				return
			}
			s.mu.Lock()
			if _, ok := s.sessions[sid]; !ok {
				ws := meta.Cwd
				if ws == "" {
					ws = filepath.Join(runsDir(), sid)
				}
				_ = os.MkdirAll(ws, 0755)
				sess := NewAgentSession(ws, s.router)
				for _, m := range meta.Messages {
					sess.Messages = append(sess.Messages, m)
				}
				sess.Timeline = append(sess.Timeline, meta.Timeline...)
				s.sessions[sid] = sess
				s.meta[sid] = &meta
			}
			s.mu.Unlock()
			writeJSON(w, 200, meta)
			return
		}

		if action == "" && r.Method == "DELETE" {
			s.mu.Lock()
			if cancel := s.cancels[sid]; cancel != nil {
				cancel()
				delete(s.cancels, sid)
			}
			delete(s.sessions, sid)
			delete(s.meta, sid)
			s.mu.Unlock()
			_ = os.Remove(filepath.Join(sessionsDir(), sid+".json"))
			writeJSON(w, 200, map[string]any{"ok": true})
			return
		}

		if action == "stop" && r.Method == "POST" {
			s.mu.Lock()
			cancel := s.cancels[sid]
			s.mu.Unlock()
			if cancel != nil {
				cancel()
			}
			writeJSON(w, 200, map[string]any{"ok": cancel != nil})
			return
		}

		if action == "model" && r.Method == "POST" {
			var req struct {
				Model string `json:"model"`
			}
			_ = json.NewDecoder(r.Body).Decode(&req)
			s.router.SetOverride(req.Model)
			writeJSON(w, 200, map[string]any{"ok": true})
			return
		}

		if action == "chat" && r.Method == "POST" {
			_ = r.ParseMultipartForm(64 << 20)
			prompt := r.FormValue("prompt")
			folder := strings.TrimSpace(r.FormValue("folder"))
			model := r.FormValue("model")

			ws := filepath.Join(runsDir(), sid)
			if folder != "" {
				if info, err := os.Stat(folder); err == nil && info.IsDir() {
					ws = folder
				}
			}
			_ = os.MkdirAll(ws, 0755)

			var attached []string
			if r.MultipartForm != nil && r.MultipartForm.File["files"] != nil {
				upDir := filepath.Join(ws, "uploads")
				_ = os.MkdirAll(upDir, 0755)
				for _, fh := range r.MultipartForm.File["files"] {
					if f, err := fh.Open(); err == nil {
						dest := filepath.Join(upDir, filepath.Base(fh.Filename))
						if b, err := io.ReadAll(f); err == nil {
							_ = os.WriteFile(dest, b, 0644)
							attached = append(attached, dest)
						}
						_ = f.Close()
					}
				}
			}

			var promptParts []string
			if len(attached) > 0 {
				promptParts = append(promptParts, "Attached files: "+strings.Join(attached, ", "))
			}
			if folder != "" && ws != folder {
				promptParts = append(promptParts, "Requested folder (not found cleanly on disk): "+folder)
			}
			if strings.TrimSpace(prompt) != "" {
				promptParts = append(promptParts, strings.TrimSpace(prompt))
			}
			fullPrompt := strings.Join(promptParts, "\n")
			if strings.TrimSpace(fullPrompt) == "" {
				http.Error(w, "empty prompt", 400)
				return
			}

			ch := make(chan StreamEvent, 512)
			ctx, cancel := context.WithCancel(context.Background())

			s.mu.Lock()
			if oldCancel := s.cancels[sid]; oldCancel != nil {
				oldCancel()
			}
			s.cancels[sid] = cancel
			sess := s.sessions[sid]
			if sess == nil {
				sess = NewAgentSession(ws, s.router)
				s.sessions[sid] = sess
			} else if folder != "" && ws == folder {
				sess.Cwd = ws
			}
			meta := s.meta[sid]
			if meta == nil {
				meta = &SessionMeta{ID: sid, Title: "New session", Cwd: sess.Cwd}
				s.meta[sid] = meta
			}
			meta.Cwd = sess.Cwd
			if meta.Title == "New session" {
				if len(attached) > 0 {
					meta.Title = filepath.Base(attached[0])
				} else if len(prompt) > 40 {
					meta.Title = prompt[:40]
				} else {
					meta.Title = prompt
				}
			}
			meta.UpdatedAt = time.Now().UTC().Format(time.RFC3339)
			s.streams[sid] = ch
			s.mu.Unlock()

			if strings.TrimSpace(model) != "" {
				s.router.SetOverride(model)
			}

			go func() {
				defer close(ch)
				defer func() {
					cancel()
					s.mu.Lock()
					delete(s.cancels, sid)
					s.mu.Unlock()
				}()
				_, err := sess.RunTurnWithContext(ctx, fullPrompt, func(ev StreamEvent) { ch <- ev })
				if err != nil {
					msg := err.Error()
					if ctx.Err() == context.Canceled {
						msg = "Stopped by user."
					}
					ch <- StreamEvent{Kind: "error", Data: map[string]any{"message": msg}}
				} else {
					var newestPath string
					var newestTime time.Time
					_ = filepath.Walk(sess.Cwd, func(p string, info os.FileInfo, err error) error {
						if err != nil || info.IsDir() || strings.Contains(p, string(filepath.Separator)+"uploads"+string(filepath.Separator)) {
							return nil
						}
						ext := strings.ToLower(filepath.Ext(p))
						if ext == ".mp4" || ext == ".mov" || ext == ".webm" || ext == ".mp3" || ext == ".wav" || ext == ".m4a" {
							if newestPath == "" || info.ModTime().After(newestTime) {
								newestPath = p
								newestTime = info.ModTime()
							}
						}
						return nil
					})
					if newestPath != "" {
						ch <- StreamEvent{Kind: "media", Data: map[string]any{"path": newestPath, "name": filepath.Base(newestPath)}}
						s.mu.Lock()
						meta.MediaPath = newestPath
						s.mu.Unlock()
					}
				}
				s.mu.Lock()
				meta.UpdatedAt = time.Now().UTC().Format(time.RFC3339)
				saveSessionDisk(meta, sess)
				s.mu.Unlock()
				ch <- StreamEvent{Kind: "done", Data: map[string]any{"ok": true}}
			}()

			writeJSON(w, 200, map[string]any{"ok": true, "id": sid})
			return
		}

		if action == "stream" && r.Method == "GET" {
			s.mu.Lock()
			ch := s.streams[sid]
			delete(s.streams, sid)
			s.mu.Unlock()
			if ch == nil {
				http.NotFound(w, r)
				return
			}
			w.Header().Set("Content-Type", "text/event-stream")
			w.Header().Set("Cache-Control", "no-cache")
			flusher, _ := w.(http.Flusher)
			for ev := range ch {
				b, _ := json.Marshal(ev.Data)
				_, _ = fmt.Fprintf(w, "event: %s\ndata: %s\n\n", ev.Kind, string(b))
				if flusher != nil {
					flusher.Flush()
				}
			}
			return
		}

		http.NotFound(w, r)
	})

	mux.HandleFunc("/api/media", func(w http.ResponseWriter, r *http.Request) {
		p := r.URL.Query().Get("path")
		if p == "" {
			http.NotFound(w, r)
			return
		}
		w.Header().Set("Cache-Control", "no-store")
		http.ServeFile(w, r, p)
	})

	mux.HandleFunc("/api/keys", func(w http.ResponseWriter, r *http.Request) {
		keys := loadKeys()
		masked := map[string]string{}
		configured := map[string]bool{}
		for _, k := range APIKeyNames {
			if v := keys[k]; v != "" {
				masked[k] = maskKey(v)
				configured[k] = true
			} else {
				masked[k] = ""
				configured[k] = false
			}
		}
		writeJSON(w, 200, map[string]any{"masked": masked, "configured": configured})
	})

	mux.HandleFunc("/api/keys/save-test", func(w http.ResponseWriter, r *http.Request) {
		var req struct {
			Provider string `json:"provider"`
			EnvKey   string `json:"env_key"`
			APIKey   string `json:"api_key"`
		}
		_ = json.NewDecoder(r.Body).Decode(&req)
		if strings.TrimSpace(req.APIKey) != "" {
			saveKeys(map[string]string{req.EnvKey: req.APIKey})
		}
		res := s.router.DiscoverModels(req.Provider)
		keys := loadKeys()
		masked := ""
		if v := keys[req.EnvKey]; v != "" {
			masked = maskKey(v)
		}
		res["masked"] = masked
		writeJSON(w, 200, res)
	})

	mux.HandleFunc("/api/debug", func(w http.ResponseWriter, r *http.Request) {
		writeJSON(w, 200, map[string]any{"checks": runChecks(s.router)})
	})

	return mux
}
