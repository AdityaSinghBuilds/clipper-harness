package main

import (
	"context"
	"crypto/sha256"
	"encoding/json"
	"fmt"
	"os"
	"path/filepath"
	"strings"
	"time"
)

type StreamEvent struct {
	Kind string
	Data any
}

type AgentSession struct {
	Cwd      string
	Router   *ModelRouter
	Messages []map[string]any
	Timeline []map[string]any
}

func NewAgentSession(cwd string, router *ModelRouter) *AgentSession {
	s := &AgentSession{
		Cwd:    cwd,
		Router: router,
	}
	s.Messages = append(s.Messages, s.systemMsg())
	return s
}

func (s *AgentSession) systemMsg() map[string]any {
	sd := skillsDir()
	var skills []string
	if entries, err := os.ReadDir(sd); err == nil {
		for _, e := range entries {
			if strings.HasSuffix(e.Name(), ".md") {
				skills = append(skills, e.Name())
			}
		}
	}
	return map[string]any{
		"role": "system",
		"content": fmt.Sprintf(
			"You are an autonomous media & engineering agent working inside %s.\n"+
				"Skills directory: %s (%v). Read a relevant skill via `read_file` when editing video, motion graphics, or audio.\n\n"+
				"Core principles (work autonomously until fully verified):\n"+
				"- Understand the user's complete intent before finishing. Inspect existing files (`list_files`, `read_file`, `search_files`) cleanly before changing or building.\n"+
				"- If the user asks ONLY for an analysis, question, or high-level plan with NO request to download, source, edit, or build, answer thoughtfully without running tools. Whenever the user asks to source/download/build/fix/deliver (even alongside \"build a plan\"), execute the full workflow via tools directly—never hand the user raw `yt-dlp` or `ffmpeg` commands to run manually.\n"+
				"- Campaign briefs are authorized promotional specs: source required songs and gameplay/reference clips autonomously. Because Instagram `/reels/audio/` URLs fail in `yt-dlp` and TikTok URLs often time out, source songs via YouTube (`yt-dlp --restrict-filenames -x --audio-format mp3 -o \"%%(id)s.%%(ext)s\" \"ytsearch1:DJ Tunez <Track> official audio\"`) and clips via `--restrict-filenames --no-playlist --socket-timeout 15 --download-sections \"*0:00-1:30\" -f \"bestvideo[height<=1080][ext=mp4]+bestaudio[ext=m4a]/best\" --merge-output-format mp4 -o \"%%(id)s.%%(ext)s\" \"ytsearch1:...\"`.\n"+
				"- Always use `rename_file` to normalize filenames with spaces, emojis, `&`, or brackets before invoking `ffmpeg`. Prefer `edit_file` over overwriting whole files.\n"+
				"- Read `skills/video_editing.md` via `read_file` before trimming, cropping, mixing, or burning text. On Windows, never pass bare `drawtext` without `fontfile='C\\:/Windows/Fonts/arial.ttf'`; use clean ASS subtitles (`ass=overlay.ass`, relative path, `ScriptType: v4.00+`, `PlayResX: 1080`, `PlayResY: 1920`, `[V4+ Styles]` with `BorderStyle`, `Alignment=8`, `Fontsize=52`, `MarginV=320`, and `[Events]` `Dialogue: 0,0:00:00.00,<exact_end>,...`) with ONE concise hook (<= 42 chars, no stray quotes, never merging two hooks).\n"+
				"- Strip horizontal letterbox bars BEFORE vertical scaling (`crop=iw:ih*0.80` or the pixel audit's suggested ratio before `scale=1080:1920:force_original_aspect_ratio=increase,crop=1080:1920`) and NEVER use `pad` or `force_original_aspect_ratio=decrease`.\n"+
				"- When using `-filter_complex` in `ffmpeg` (e.g. `[0:v]ass=overlay.ass[v]`), ALWAYS pass `-map \"[v]\" -map 1:a:0` (or exact single audio stream) so the output MP4 has only ONE video stream—never duplicate unsubtitled + subtitled video tracks.\n"+
				"- Before cutting any source video, call `vision_inspect` (using `start_sec`/`end_sec` to zoom into candidate sections when helpful) and choose continuous timestamps where every frame matches the hook. After rendering any MP4, always verify both `ffprobe` and `vision_inspect` (`BLACK_BARS=NONE`, `MULTIPLE_VIDEO_STREAMS` absent, verbatim hook text present on frames, center subject clear, and zero mismatched frames) before reporting completion.",
			s.Cwd, sd, skills,
		),
	}
}

func callSignature(name string, args map[string]any) string {
	b, _ := json.Marshal(args)
	sum := sha256.Sum256([]byte(name + ":" + string(b)))
	return fmt.Sprintf("%x", sum)
}

func isMutatingTool(name string) bool {
	switch name {
	case "shell", "write_file", "edit_file", "rename_file", "generate_voice":
		return true
	default:
		return false
	}
}

func newestMP4(cwd string) (string, time.Time) {
	var bestPath string
	var bestTime time.Time
	_ = filepath.Walk(cwd, func(p string, info os.FileInfo, err error) error {
		if err != nil || info.IsDir() || strings.Contains(p, string(filepath.Separator)+"uploads"+string(filepath.Separator)) {
			return nil
		}
		if strings.EqualFold(filepath.Ext(p), ".mp4") {
			if bestPath == "" || info.ModTime().After(bestTime) {
				bestPath = p
				bestTime = info.ModTime()
			}
		}
		return nil
	})
	return bestPath, bestTime
}

func compactForModel(msgs []map[string]any) []map[string]any {
	if len(msgs) == 0 {
		return nil
	}
	keepFullFrom := len(msgs) - 14
	if keepFullFrom < 1 {
		keepFullFrom = 1
	}
	out := make([]map[string]any, 0, len(msgs))
	for i, m := range msgs {
		cp := map[string]any{}
		for k, v := range m {
			if k == "reasoning_content" {
				continue
			}
			cp[k] = v
		}
		if i > 0 && i < keepFullFrom {
			if role, _ := cp["role"].(string); role == "tool" {
				if c, _ := cp["content"].(string); len(c) > 600 {
					cp["content"] = c[:300] + "\n...[older output compacted]...\n" + c[len(c)-250:]
				}
			}
		}
		out = append(out, cp)
	}
	return out
}

func (s *AgentSession) appendTimeline(kind string, item map[string]any) {
	cp := map[string]any{"kind": kind}
	for k, v := range item {
		cp[k] = v
	}
	s.Timeline = append(s.Timeline, cp)
}

func (s *AgentSession) RunTurn(prompt string, emit func(StreamEvent)) (string, error) {
	return s.RunTurnWithContext(context.Background(), prompt, emit)
}

func (s *AgentSession) RunTurnWithContext(ctx context.Context, prompt string, emit func(StreamEvent)) (string, error) {
	if len(s.Messages) == 0 {
		s.Messages = append(s.Messages, s.systemMsg())
	} else {
		s.Messages[0] = s.systemMsg()
	}
	s.Messages = append(s.Messages, map[string]any{"role": "user", "content": prompt})
	s.appendTimeline("user", map[string]any{"text": prompt})

	tools := toolSchemas()
	startMP4, startMP4Time := newestMP4(s.Cwd)
	needsVerify := ""
	verifyNudges := 0
	lastSig := ""
	consecutiveRepeat := 0
	consecutiveFails := 0

	const maxSafetySteps = 200
	for step := 0; step < maxSafetySteps; step++ {
		if ctx.Err() != nil {
			return "", ctx.Err()
		}

		var startedThink, endedThink, startedReply bool
		var thinkBuf, textBuf strings.Builder
		tThink := time.Now()

		onToken := func(kind string, delta string) {
			if delta == "" {
				return
			}
			switch kind {
			case "thinking_delta":
				if !startedThink {
					startedThink = true
					tThink = time.Now()
					if emit != nil {
						emit(StreamEvent{Kind: "thinking_start", Data: map[string]any{}})
					}
				}
				thinkBuf.WriteString(delta)
				if emit != nil {
					emit(StreamEvent{Kind: "thinking_delta", Data: map[string]any{"delta": delta}})
				}
			case "text_delta":
				if startedThink && !endedThink {
					endedThink = true
					if emit != nil {
						emit(StreamEvent{Kind: "thinking_end", Data: map[string]any{"duration_ms": time.Since(tThink).Milliseconds()}})
					}
				}
				if !startedReply {
					startedReply = true
					if emit != nil {
						emit(StreamEvent{Kind: "reply_start", Data: map[string]any{}})
					}
				}
				textBuf.WriteString(delta)
				if emit != nil {
					emit(StreamEvent{Kind: "reply_delta", Data: map[string]any{"delta": delta}})
				}
			}
		}

		msg, modelUsed, err := s.Router.ChatWithToolsStream(ctx, compactForModel(s.Messages), tools, onToken)
		if startedThink && !endedThink {
			endedThink = true
			if emit != nil {
				emit(StreamEvent{Kind: "thinking_end", Data: map[string]any{"duration_ms": time.Since(tThink).Milliseconds()}})
			}
		}
		if startedThink && thinkBuf.Len() > 0 {
			s.appendTimeline("thinking", map[string]any{
				"text":        thinkBuf.String(),
				"duration_ms": time.Since(tThink).Milliseconds(),
			})
		}

		if err != nil {
			if startedReply && emit != nil {
				emit(StreamEvent{Kind: "reply_end", Data: map[string]any{"text": textBuf.String(), "model": modelUsed}})
			}
			return "", err
		}

		s.Messages = append(s.Messages, msg)
		rawCalls, _ := msg["tool_calls"].([]any)

		if len(rawCalls) == 0 {
			reply, _ := msg["content"].(string)
			reply = strings.TrimSpace(reply)
			if needsVerify != "" && verifyNudges < 4 {
				verifyNudges++
				if startedReply && emit != nil {
					emit(StreamEvent{Kind: "reply_end", Data: map[string]any{"text": reply, "model": modelUsed}})
					if reply != "" {
						s.appendTimeline("assistant", map[string]any{"text": reply, "model": modelUsed})
					}
				}
				s.Messages = append(s.Messages, map[string]any{
					"role": "user",
					"content": fmt.Sprintf(
						"VERIFICATION REQUIRED: You rendered or modified %s, which has not passed `vision_inspect` yet. Inspect \"%s\" now with `vision_inspect` checking: (1) BLACK_BARS=NONE and no MULTIPLE_VIDEO_STREAMS error, (2) exact burnt-in hook text quoted verbatim (or OVERLAY_TEXT=NONE), and (3) every frame matches the hook cleanly without obstructing the main subject. Fix any defect before finishing.",
						filepath.Base(needsVerify), needsVerify,
					),
				})
				continue
			}
			if emit != nil {
				if !startedReply && reply != "" {
					emit(StreamEvent{Kind: "reply_start", Data: map[string]any{}})
					emit(StreamEvent{Kind: "reply_delta", Data: map[string]any{"delta": reply}})
				}
				emit(StreamEvent{Kind: "reply_end", Data: map[string]any{"text": reply, "model": modelUsed}})
			}
			if reply != "" {
				s.appendTimeline("assistant", map[string]any{"text": reply, "model": modelUsed})
			}
			return reply, nil
		}

		if startedReply && emit != nil {
			txt := strings.TrimSpace(textBuf.String())
			emit(StreamEvent{Kind: "reply_end", Data: map[string]any{"text": txt, "model": modelUsed}})
			if txt != "" {
				s.appendTimeline("assistant", map[string]any{"text": txt, "model": modelUsed})
			}
		}

		stepProgress := false
		for _, item := range rawCalls {
			if ctx.Err() != nil {
				return "", ctx.Err()
			}
			tc, _ := item.(map[string]any)
			id, _ := tc["id"].(string)
			fnObj, _ := tc["function"].(map[string]any)
			name, _ := fnObj["name"].(string)
			rawArgs, _ := fnObj["arguments"].(string)

			args := map[string]any{}
			_ = json.Unmarshal([]byte(rawArgs), &args)

			if emit != nil {
				emit(StreamEvent{Kind: "tool_start", Data: map[string]any{"tool": name, "args": args}})
			}

			sig := callSignature(name, args)
			if sig == lastSig && !isMutatingTool(name) {
				consecutiveRepeat++
			} else {
				lastSig = sig
				consecutiveRepeat = 0
			}

			var ok bool
			var out string
			var liveOut strings.Builder
			t0 := time.Now()
			if consecutiveRepeat >= 2 {
				ok = false
				out = "ERROR: Repeated identical tool call in a row with no file changes. Inspect what changed or try a different step."
			} else {
				res, err := executeToolWithContext(ctx, name, args, s.Router, s.Cwd, func(chunk string) {
					liveOut.WriteString(chunk)
					if emit != nil {
						emit(StreamEvent{Kind: "tool_output", Data: map[string]any{"tool": name, "delta": chunk}})
					}
				})
				if err != nil {
					ok = false
					out = "ERROR: " + err.Error()
				} else {
					ok = true
					if name == "shell" {
						var parsed map[string]any
						if json.Unmarshal([]byte(res), &parsed) == nil {
							if ec, has := parsed["exit_code"].(float64); has && ec != 0 {
								ok = false
							}
						}
					}
					out = res
					if ok {
						stepProgress = true
						if isMutatingTool(name) {
							lastSig = ""
							consecutiveRepeat = 0
						}
					}
					if name == "shell" && ok {
						if curMP4, curTime := newestMP4(s.Cwd); curMP4 != "" && (curMP4 != startMP4 || curTime.After(startMP4Time)) {
							if cmdStr, _ := args["command"].(string); strings.Contains(strings.ToLower(cmdStr), "ffmpeg") {
								needsVerify = curMP4
								startMP4 = curMP4
								startMP4Time = curTime
							}
						}
					} else if name == "vision_inspect" && ok {
						if mp, _ := args["media_path"].(string); mp != "" {
							upper := strings.ToUpper(out)
							if !strings.Contains(upper, "BLACK_BARS_DETECTED") && !strings.Contains(upper, "MULTIPLE_VIDEO_STREAMS") && !strings.Contains(upper, "VERDICT: FAIL") {
								needsVerify = ""
							}
						}
					}
				}
			}
			ms := time.Since(t0).Milliseconds()
			summary := compactTail(out, 1200)

			if emit != nil {
				emit(StreamEvent{
					Kind: "tool_end",
					Data: map[string]any{
						"tool":        name,
						"ok":          ok,
						"duration_ms": ms,
						"summary":     summary,
					},
				})
			}
			s.appendTimeline("tool", map[string]any{
				"tool":        name,
				"args":        args,
				"ok":          ok,
				"duration_ms": ms,
				"summary":     summary,
			})

			toolContent := out
			if name == "shell" || name == "transcribe_words" {
				toolContent = compactTail(out, MaxOutputChars)
			} else if len(out) > 16000 {
				toolContent = out[:16000] + "\n...[truncated]..."
			}

			s.Messages = append(s.Messages, map[string]any{
				"role":         "tool",
				"tool_call_id": id,
				"name":         name,
				"content":      toolContent,
			})
		}

		if stepProgress {
			consecutiveFails = 0
		} else {
			consecutiveFails++
			if consecutiveFails >= 8 {
				return "", fmt.Errorf("stalled after %d consecutive failing steps without progress", consecutiveFails)
			}
		}
	}
	return "", fmt.Errorf("stopped after safety limit (%d steps)", maxSafetySteps)
}
