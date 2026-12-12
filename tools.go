package main

import (
	"bufio"
	"bytes"
	"context"
	"encoding/base64"
	"encoding/json"
	"fmt"
	"image"
	"image/color"
	"image/draw"
	"image/jpeg"
	_ "image/png"
	"io"
	"mime/multipart"
	"net/http"
	"os"
	"os/exec"
	"path/filepath"
	"regexp"
	"sort"
	"strings"
	"sync"
	"syscall"
	"time"

	"github.com/ledongthuc/pdf"
)

const MaxOutputChars = 8000

func compactTail(s string, limit int) string {
	if len(s) <= limit {
		return s
	}
	return fmt.Sprintf("...[truncated %d chars]...\n%s", len(s)-limit, s[len(s)-limit:])
}

func resolvePath(p string, cwd string) string {
	if filepath.IsAbs(p) {
		return p
	}
	return filepath.Join(cwd, p)
}

func toolSchemas() []map[string]any {
	return []map[string]any{
		{
			"type": "function",
			"function": map[string]any{
				"name":        "shell",
				"description": "Execute any terminal command (ffmpeg, ffprobe, yt-dlp, python, dir) in the active workspace.",
				"parameters": map[string]any{
					"type": "object",
					"properties": map[string]any{
						"command":     map[string]any{"type": "string"},
						"timeout_sec": map[string]any{"type": "integer", "default": 180},
					},
					"required": []string{"command"},
				},
			},
		},
		{
			"type": "function",
			"function": map[string]any{
				"name":        "list_files",
				"description": "List files and sizes in the workspace or a specified directory.",
				"parameters": map[string]any{
					"type":       "object",
					"properties": map[string]any{"path": map[string]any{"type": "string", "default": "."}},
				},
			},
		},
		{
			"type": "function",
			"function": map[string]any{
				"name":        "search_files",
				"description": "Search text or regex pattern across files in the workspace or a subfolder.",
				"parameters": map[string]any{
					"type": "object",
					"properties": map[string]any{
						"query": map[string]any{"type": "string"},
						"path":  map[string]any{"type": "string", "default": "."},
					},
					"required": []string{"query"},
				},
			},
		},
		{
			"type": "function",
			"function": map[string]any{
				"name":        "read_file",
				"description": "Read text, JSON, Markdown skills (supports start_line/end_line), or extract text + links from a PDF.",
				"parameters": map[string]any{
					"type": "object",
					"properties": map[string]any{
						"path":       map[string]any{"type": "string"},
						"start_line": map[string]any{"type": "integer"},
						"end_line":   map[string]any{"type": "integer"},
					},
					"required": []string{"path"},
				},
			},
		},
		{
			"type": "function",
			"function": map[string]any{
				"name":        "write_file",
				"description": "Create or overwrite scripts, HTML, .ass subtitles, or notes on disk.",
				"parameters": map[string]any{
					"type": "object",
					"properties": map[string]any{
						"path":    map[string]any{"type": "string"},
						"content": map[string]any{"type": "string"},
					},
					"required": []string{"path", "content"},
				},
			},
		},
		{
			"type": "function",
			"function": map[string]any{
				"name":        "edit_file",
				"description": "Replace an exact target snippet inside an existing file without rewriting the whole file.",
				"parameters": map[string]any{
					"type": "object",
					"properties": map[string]any{
						"path":        map[string]any{"type": "string"},
						"target":      map[string]any{"type": "string"},
						"replacement": map[string]any{"type": "string"},
					},
					"required": []string{"path", "target", "replacement"},
				},
			},
		},
		{
			"type": "function",
			"function": map[string]any{
				"name":        "rename_file",
				"description": "Rename or move a file natively (handles emojis, spaces, and special characters safely).",
				"parameters": map[string]any{
					"type": "object",
					"properties": map[string]any{
						"old_path": map[string]any{"type": "string"},
						"new_path": map[string]any{"type": "string"},
					},
					"required": []string{"old_path", "new_path"},
				},
			},
		},
		{
			"type": "function",
			"function": map[string]any{
				"name":        "vision_inspect",
				"description": "Targeted 3x3 contact sheet QA (hook, title card, cuts, motion beats, CTA) with 9:16 safe-zone guides, black-bar pixel audit, FFprobe/LUFS telemetry, and 5-axis PASS/FAIL scoring via Nemotron VL / Gemini Flash.",
				"parameters": map[string]any{
					"type": "object",
					"properties": map[string]any{
						"media_path":      map[string]any{"type": "string"},
						"question":        map[string]any{"type": "string"},
						"start_sec":       map[string]any{"type": "number"},
						"end_sec":         map[string]any{"type": "number"},
						"draw_safe_zones": map[string]any{"type": "boolean", "default": true},
						"spec_path":       map[string]any{"type": "string", "default": "campaign_spec.json"},
						"edit_plan_path":  map[string]any{"type": "string", "default": "edit_plan.json"},
					},
					"required": []string{"media_path", "question"},
				},
			},
		},
		{
			"type": "function",
			"function": map[string]any{
				"name":        "generate_voice",
				"description": "Generate expressive TTS audio (Groq Orpheus). Only call when voiceover is requested.",
				"parameters": map[string]any{
					"type": "object",
					"properties": map[string]any{
						"text":       map[string]any{"type": "string"},
						"voice":      map[string]any{"type": "string", "default": "troy"},
						"output_wav": map[string]any{"type": "string", "default": "voice.wav"},
					},
					"required": []string{"text"},
				},
			},
		},
		{
			"type": "function",
			"function": map[string]any{
				"name":        "transcribe_words",
				"description": "Transcribe word-level timestamps from an audio file via Groq Whisper.",
				"parameters": map[string]any{
					"type":       "object",
					"properties": map[string]any{"audio_path": map[string]any{"type": "string"}},
					"required":   []string{"audio_path"},
				},
			},
		},
		{
			"type": "function",
			"function": map[string]any{
				"name":        "compile_campaign_pdf",
				"description": "Parse a Whop Content Rewards / campaign brief PDF (text, tables, hyperlinks, and visual watermark/layout pages) into a strict schema-validated campaign_spec.json.",
				"parameters": map[string]any{
					"type": "object",
					"properties": map[string]any{
						"pdf_path":    map[string]any{"type": "string", "description": "Path to the campaign PDF"},
						"output_spec": map[string]any{"type": "string", "default": "campaign_spec.json"},
					},
					"required": []string{"pdf_path"},
				},
			},
		},
		{
			"type": "function",
			"function": map[string]any{
				"name":        "validate_compliance",
				"description": "Hard pre-export compliance gate verifying duration, 1080x1920 resolution, single H.264 stream, -14 LUFS loudness, banned words, and mandatory verbatim overlays against campaign_spec.json.",
				"parameters": map[string]any{
					"type": "object",
					"properties": map[string]any{
						"video_path":      map[string]any{"type": "string"},
						"spec_path":       map[string]any{"type": "string", "default": "campaign_spec.json"},
						"transcript_path": map[string]any{"type": "string", "default": "transcript_words.json"},
						"edit_plan_path":  map[string]any{"type": "string", "default": "edit_plan.json"},
						"overlay_texts":   map[string]any{"type": "array", "items": map[string]any{"type": "string"}},
					},
					"required": []string{"video_path"},
				},
			},
		},
		{
			"type": "function",
			"function": map[string]any{
				"name":        "fetch_subtitles",
				"description": "Fetch and deduplicate YouTube .vtt/.srt subtitles via yt-dlp into transcript.txt without downloading heavy video files first.",
				"parameters": map[string]any{
					"type": "object",
					"properties": map[string]any{
						"url_or_query": map[string]any{"type": "string"},
						"output_txt":   map[string]any{"type": "string", "default": "transcript.txt"},
					},
					"required": []string{"url_or_query"},
				},
			},
		},
		{
			"type": "function",
			"function": map[string]any{
				"name":        "transcribe_media",
				"description": "Transcribe any-length local video or audio into global word-level transcript_words.json + silence map + RMS energy profile using chunked 16kHz mono MP3 and Groq whisper-large-v3-turbo.",
				"parameters": map[string]any{
					"type": "object",
					"properties": map[string]any{
						"media_path":  map[string]any{"type": "string"},
						"output_json": map[string]any{"type": "string", "default": "transcript_words.json"},
						"output_txt":  map[string]any{"type": "string", "default": "transcript.txt"},
					},
					"required": []string{"media_path"},
				},
			},
		},
		{
			"type": "function",
			"function": map[string]any{
				"name":        "analyze_transcript",
				"description": "Scan a full transcript against campaign_spec.json, rank top viral hooks or multi-part stories, snap cuts to Whisper word boundaries, and write edit_plan.json.",
				"parameters": map[string]any{
					"type": "object",
					"properties": map[string]any{
						"transcript_path":     map[string]any{"type": "string", "default": "transcript_words.json"},
						"spec_path":           map[string]any{"type": "string", "default": "campaign_spec.json"},
						"media_path":          map[string]any{"type": "string"},
						"focus":               map[string]any{"type": "string"},
						"target_duration_sec": map[string]any{"type": "number"},
						"output_plan":         map[string]any{"type": "string", "default": "edit_plan.json"},
					},
					"required": []string{"transcript_path"},
				},
			},
		},
		{
			"type": "function",
			"function": map[string]any{
				"name":        "smart_reframe",
				"description": "Scene-aware 9:16 reframing using PySceneDetect shot boundaries, MediaPipe Tasks FaceDetector (with OpenCV saliency fallback), dead-zone temporal smoothing, and automatic 2-panel split-screen. ALWAYS pass edit_plan_path (or start_sec/end_sec) on long VODs so only the selected seconds are reframed.",
				"parameters": map[string]any{
					"type": "object",
					"properties": map[string]any{
						"video_path":              map[string]any{"type": "string"},
						"edit_plan_path":          map[string]any{"type": "string", "description": "Reframe ONLY the selected segments in edit_plan.json (fast on long VODs)"},
						"start_sec":               map[string]any{"type": "number", "description": "Optional window start for single-segment reframing"},
						"end_sec":                 map[string]any{"type": "number", "description": "Optional window end for single-segment reframing"},
						"output_path":             map[string]any{"type": "string", "default": "reframed_9x16.mp4"},
						"split_screen_broll_path": map[string]any{"type": "string"},
						"spec_path":               map[string]any{"type": "string", "default": "campaign_spec.json"},
					},
				},
			},
		},
		{
			"type": "function",
			"function": map[string]any{
				"name":        "assemble_base_video",
				"description": "Execute edit_plan.json in FFmpeg: merge cold_open + segments with duration-preserving J-cuts, pacing silence compression, procedural SFX cues, emphasis punch-in zooms, and -14 LUFS audio mastering.",
				"parameters": map[string]any{
					"type": "object",
					"properties": map[string]any{
						"edit_plan_path":  map[string]any{"type": "string", "default": "edit_plan.json"},
						"video_path":      map[string]any{"type": "string", "description": "Optional reframed source video override (omit when smart_reframe wrote per-segment reframed_media into edit_plan.json)"},
						"transcript_path": map[string]any{"type": "string", "default": "transcript_words.json"},
						"bgm_path":        map[string]any{"type": "string"},
						"voiceover_path":  map[string]any{"type": "string"},
						"spec_path":       map[string]any{"type": "string", "default": "campaign_spec.json"},
						"output_path":     map[string]any{"type": "string", "default": "assembled_base.mp4"},
					},
					"required": []string{"edit_plan_path"},
				},
			},
		},
		{
			"type": "function",
			"function": map[string]any{
				"name":        "render_motion_overlay",
				"description": "Render deterministic virtual-clock transparent RGBA motion overlays (KineticCaptions, HookTitleCard, CalloutCard, ComplianceLayer) via offline Playwright/Chromium and composite cleanly onto base_video_path in one FFmpeg pass.",
				"parameters": map[string]any{
					"type": "object",
					"properties": map[string]any{
						"base_video_path":  map[string]any{"type": "string", "default": "assembled_base.mp4"},
						"edit_plan_path":   map[string]any{"type": "string", "default": "edit_plan.json"},
						"transcript_path":  map[string]any{"type": "string", "default": "transcript_words.json"},
						"spec_path":        map[string]any{"type": "string", "default": "campaign_spec.json"},
						"quality":          map[string]any{"type": "string", "enum": []string{"draft", "final"}, "default": "final"},
						"fps":              map[string]any{"type": "integer", "default": 30},
						"enable_captions":  map[string]any{"type": "boolean"},
						"show_safe_guides": map[string]any{"type": "boolean", "default": false},
						"output_path":      map[string]any{"type": "string", "default": "final_clip.mp4"},
					},
					"required": []string{"base_video_path"},
				},
			},
		},
	}
}

func findWorkersRoot(cwd string) string {
	candidates := []string{cwd}
	if exe, err := os.Executable(); err == nil {
		candidates = append(candidates, filepath.Dir(exe))
	}
	if wd, err := os.Getwd(); err == nil {
		candidates = append(candidates, wd)
	}
	for _, base := range candidates {
		cur := base
		for i := 0; i < 4; i++ {
			if info, err := os.Stat(filepath.Join(cur, "workers")); err == nil && info.IsDir() {
				return cur
			}
			parent := filepath.Dir(cur)
			if parent == cur {
				break
			}
			cur = parent
		}
	}
	return cwd
}

func runPythonWorker(ctx context.Context, moduleName string, payload map[string]any, cwd string, timeoutSec int) (string, error) {
	if timeoutSec <= 0 {
		timeoutSec = 300
	}
	wCtx, cancel := context.WithTimeout(ctx, time.Duration(timeoutSec)*time.Second)
	defer cancel()

	root := findWorkersRoot(cwd)
	pyBin := ""
	venvWin := filepath.Join(root, ".venv", "Scripts", "python.exe")
	venvUnix := filepath.Join(root, ".venv", "bin", "python")
	if info, err := os.Stat(venvWin); err == nil && !info.IsDir() {
		pyBin = venvWin
	} else if info, err := os.Stat(venvUnix); err == nil && !info.IsDir() {
		pyBin = venvUnix
	}
	if pyBin == "" {
		var err error
		pyBin, err = exec.LookPath("python")
		if err != nil {
			pyBin, err = exec.LookPath("python3")
			if err != nil {
				pyBin = "python"
			}
		}
	}

	reqMap := map[string]any{}
	for k, v := range payload {
		reqMap[k] = v
	}
	reqMap["cwd"] = cwd
	inBytes, err := json.Marshal(reqMap)
	if err != nil {
		return "", err
	}

	cmd := exec.CommandContext(wCtx, pyBin, "-m", "workers."+moduleName)
	cmd.Dir = cwd
	cmd.Stdin = bytes.NewReader(inBytes)
	env := os.Environ()
	pyPath := root
	if existing := os.Getenv("PYTHONPATH"); existing != "" {
		pyPath = root + string(os.PathListSeparator) + existing
	}
	env = append(env, "PYTHONPATH="+pyPath, "PYTHONIOENCODING=utf-8", "PYTHONUTF8=1")
	cmd.Env = env
	cmd.SysProcAttr = &syscall.SysProcAttr{
		HideWindow:    true,
		CreationFlags: 0x08000000,
	}

	var stdout, stderr bytes.Buffer
	cmd.Stdout = &stdout
	cmd.Stderr = &stderr

	runErr := cmd.Run()
	outStr := strings.TrimSpace(stdout.String())
	errStr := strings.TrimSpace(stderr.String())

	if outStr != "" {
		var parsed map[string]any
		if json.Unmarshal([]byte(outStr), &parsed) == nil {
			if okVal, has := parsed["ok"].(bool); has && !okVal {
				msg, _ := parsed["error"].(string)
				if msg == "" {
					msg = outStr
				}
				return "", fmt.Errorf("worker %s failed: %s", moduleName, msg)
			}
			return compactTail(outStr, MaxOutputChars), nil
		}
	}
	if runErr != nil {
		if errStr != "" {
			return "", fmt.Errorf("worker %s error (%v): %s", moduleName, runErr, compactTail(errStr, 1600))
		}
		return "", fmt.Errorf("worker %s error: %v", moduleName, runErr)
	}
	return compactTail(outStr, MaxOutputChars), nil
}

func runShell(command string, timeoutSec int, cwd string) map[string]any {
	return runShellStream(context.Background(), command, timeoutSec, cwd, nil)
}

func runShellStream(parentCtx context.Context, command string, timeoutSec int, cwd string, onChunk func(string)) map[string]any {
	if timeoutSec < 5 {
		timeoutSec = 180
	}
	ctx, cancel := context.WithTimeout(parentCtx, time.Duration(timeoutSec)*time.Second)
	defer cancel()

	cmd := exec.CommandContext(ctx, "cmd")
	cmd.Dir = cwd
	cmd.SysProcAttr = &syscall.SysProcAttr{
		HideWindow:    true,
		CreationFlags: 0x08000000,
		CmdLine:       "cmd /C chcp 65001>nul && " + command,
	}

	var outMu sync.Mutex
	var stdout, stderr bytes.Buffer
	outPipe, _ := cmd.StdoutPipe()
	errPipe, _ := cmd.StderrPipe()
	if err := cmd.Start(); err != nil {
		return map[string]any{
			"exit_code": -1,
			"stdout":    "",
			"stderr":    err.Error(),
		}
	}

	var wg sync.WaitGroup
	readPipe := func(r io.Reader, dst *bytes.Buffer) {
		defer wg.Done()
		if r == nil {
			return
		}
		sc := bufio.NewScanner(r)
		sc.Buffer(make([]byte, 8*1024), 512*1024)
		sc.Split(splitCRLF)
		for sc.Scan() {
			line := sc.Text()
			outMu.Lock()
			dst.WriteString(line)
			dst.WriteByte('\n')
			outMu.Unlock()
			if onChunk != nil && strings.TrimSpace(line) != "" {
				onChunk(line + "\n")
			}
		}
	}
	wg.Add(2)
	go readPipe(outPipe, &stdout)
	go readPipe(errPipe, &stderr)
	wg.Wait()
	err := cmd.Wait()

	exitCode := 0
	if err != nil {
		if ee, ok := err.(*exec.ExitError); ok {
			exitCode = ee.ExitCode()
		} else {
			exitCode = -1
			if stderr.Len() == 0 {
				stderr.WriteString(err.Error())
			}
		}
	}
	errStr := stderr.String()
	if exitCode != 0 && (strings.Contains(errStr, "Fontconfig") || (strings.Contains(command, "drawtext") && !strings.Contains(command, "fontfile="))) {
		errStr += "\nHINT: Windows ffmpeg crashes on bare drawtext without fontfile='C\\:/Windows/Fonts/arial.ttf'. Use clean ASS subtitles (`ass=overlay.ass`) via write_file + ffmpeg, or pass fontfile='C\\:/Windows/Fonts/arial.ttf'."
	}
	if exitCode != 0 && strings.Contains(strings.ToLower(command), "yt-dlp") &&
		(strings.Contains(errStr, "Unsupported URL") || strings.Contains(errStr, "timed out") || strings.Contains(command, "instagram.com") || strings.Contains(command, "tiktok.com")) {
		errStr += "\nHINT: yt-dlp cannot fetch Instagram /reels/audio/ or blocked TikTok links. Search and download the exact track/clip on YouTube instead via yt-dlp --restrict-filenames --no-playlist --socket-timeout 15 ... \"ytsearch1:...\"."
	}
	return map[string]any{
		"exit_code": exitCode,
		"stdout":    compactTail(stdout.String(), MaxOutputChars),
		"stderr":    compactTail(errStr, MaxOutputChars),
	}
}

func splitCRLF(data []byte, atEOF bool) (advance int, token []byte, err error) {
	if atEOF && len(data) == 0 {
		return 0, nil, nil
	}
	for i, b := range data {
		if b == '\n' || b == '\r' {
			return i + 1, data[:i], nil
		}
	}
	if atEOF {
		return len(data), data, nil
	}
	return 0, nil, nil
}

func listFiles(p string, cwd string) ([]string, error) {
	target := resolvePath(p, cwd)
	entries, err := os.ReadDir(target)
	if err != nil {
		return nil, err
	}
	var out []string
	for _, e := range entries {
		info, err := e.Info()
		if err != nil {
			continue
		}
		if e.IsDir() {
			out = append(out, e.Name()+"/")
		} else {
			sz := info.Size()
			h := fmt.Sprintf("%d B", sz)
			if sz >= 1048576 {
				h = fmt.Sprintf("%.1f MB", float64(sz)/1048576.0)
			} else if sz >= 1024 {
				h = fmt.Sprintf("%.1f KB", float64(sz)/1024.0)
			}
			out = append(out, fmt.Sprintf("%s (%s)", e.Name(), h))
		}
	}
	sort.Strings(out)
	if len(out) > 200 {
		out = out[:200]
	}
	return out, nil
}

func readFile(p string, cwd string) (string, error) {
	return readFileRange(p, 0, 0, cwd)
}

func readFileRange(p string, startLine int, endLine int, cwd string) (string, error) {
	target := resolvePath(p, cwd)
	if _, err := os.Stat(target); err != nil && !filepath.IsAbs(p) && strings.HasSuffix(strings.ToLower(p), ".md") {
		cand := filepath.Join(skillsDir(), filepath.Base(p))
		if _, err2 := os.Stat(cand); err2 == nil {
			target = cand
		}
	}
	if strings.EqualFold(filepath.Ext(target), ".pdf") {
		f, r, err := pdf.Open(target)
		if err != nil {
			return "", err
		}
		defer f.Close()
		var buf bytes.Buffer
		numPages := r.NumPage()
		fonts := make(map[string]*pdf.Font)
		for i := 1; i <= numPages; i++ {
			pg := r.Page(i)
			if pg.V.IsNull() {
				continue
			}
			for _, name := range pg.Fonts() {
				if _, ok := fonts[name]; !ok {
					fn := pg.Font(name)
					fonts[name] = &fn
				}
			}
			txt, err := pg.GetPlainText(fonts)
			if err != nil {
				continue
			}
			clean := strings.Join(strings.Fields(txt), " ")
			if clean != "" {
				fmt.Fprintf(&buf, "--- Page %d ---\n%s\n\n", i, clean)
			}
		}
		if buf.Len() == 0 {
			if b, err := r.GetPlainText(); err == nil {
				var rawBuf bytes.Buffer
				_, _ = rawBuf.ReadFrom(b)
				buf.WriteString(strings.Join(strings.Fields(rawBuf.String()), " "))
			}
		}
		if rawBytes, err := os.ReadFile(target); err == nil {
			re := regexp.MustCompile(`/URI\s*\(([^)]+)\)`)
			seen := map[string]bool{}
			var links []string
			for _, m := range re.FindAllSubmatch(rawBytes, -1) {
				u := strings.TrimSpace(string(m[1]))
				if u != "" && !seen[u] {
					seen[u] = true
					links = append(links, u)
				}
			}
			if len(links) > 0 {
				buf.WriteString("--- Embedded PDF Links ---\n")
				buf.WriteString(strings.Join(links, "\n"))
			}
		}
		out := buf.String()
		if len(out) > 24000 {
			out = out[:24000] + "\n...[PDF truncated at 24000 chars]..."
		}
		return out, nil
	}
	raw, err := os.ReadFile(target)
	if err != nil {
		return "", err
	}
	lines := strings.Split(strings.ReplaceAll(string(raw), "\r\n", "\n"), "\n")
	total := len(lines)
	if startLine <= 0 {
		startLine = 1
	}
	if endLine <= 0 || endLine > total {
		endLine = total
	}
	if startLine > total {
		return fmt.Sprintf("[Lines 0/0 of %d]", total), nil
	}
	var out strings.Builder
	fmt.Fprintf(&out, "[Lines %d-%d of %d in %s]\n", startLine, endLine, total, filepath.Base(target))
	for i := startLine; i <= endLine; i++ {
		line := lines[i-1]
		if out.Len()+len(line)+16 > 20000 {
			fmt.Fprintf(&out, "...[truncated at line %d of %d; pass start_line=%d to continue]...", i-1, total, i)
			break
		}
		fmt.Fprintf(&out, "%d: %s\n", i, line)
	}
	return out.String(), nil
}

func editFileTool(p, targetStr, replStr, cwd string) (string, error) {
	if targetStr == "" {
		return "", fmt.Errorf("missing target string")
	}
	target := resolvePath(p, cwd)
	raw, err := os.ReadFile(target)
	if err != nil {
		return "", err
	}
	s := string(raw)
	if !strings.Contains(s, targetStr) {
		return "", fmt.Errorf("target text not found in %s", p)
	}
	updated := strings.ReplaceAll(s, targetStr, replStr)
	if strings.EqualFold(filepath.Ext(target), ".ass") {
		if err := validateASS(updated); err != nil {
			return "", err
		}
	}
	if err := os.WriteFile(target, []byte(updated), 0644); err != nil {
		return "", err
	}
	return fmt.Sprintf("Edited %s (%d bytes)", target, len(updated)), nil
}

func searchFiles(query, subPath, cwd string) (string, error) {
	if query == "" {
		return "", fmt.Errorf("missing query")
	}
	root := resolvePath(subPath, cwd)
	re, err := regexp.Compile("(?i)" + query)
	if err != nil {
		re = regexp.MustCompile(regexp.QuoteMeta(query))
	}
	var matches []string
	_ = filepath.Walk(root, func(p string, info os.FileInfo, err error) error {
		if err != nil || info.IsDir() || info.Size() > 1024*1024 {
			return nil
		}
		ext := strings.ToLower(filepath.Ext(p))
		switch ext {
		case ".mp4", ".mov", ".mp3", ".wav", ".jpg", ".jpeg", ".png", ".pdf", ".exe", ".dll":
			return nil
		}
		raw, err := os.ReadFile(p)
		if err != nil {
			return nil
		}
		rel, _ := filepath.Rel(cwd, p)
		lines := strings.Split(strings.ReplaceAll(string(raw), "\r\n", "\n"), "\n")
		for idx, line := range lines {
			if re.MatchString(line) {
				if len(line) > 180 {
					line = line[:180] + "..."
				}
				matches = append(matches, fmt.Sprintf("%s:%d: %s", rel, idx+1, line))
				if len(matches) >= 80 {
					return filepath.SkipAll
				}
			}
		}
		return nil
	})
	if len(matches) == 0 {
		return "No matches found for: " + query, nil
	}
	return strings.Join(matches, "\n"), nil
}

func validateASS(content string) error {
	low := strings.ToLower(content)
	if !strings.Contains(low, "[script info]") || !strings.Contains(low, "scripttype: v4.00+") {
		return fmt.Errorf("invalid ASS: missing `[Script Info]` / `ScriptType: v4.00+` — call read_file(\"skills/video_editing.md\") and use its exact ASS template")
	}
	if !strings.Contains(low, "playresx:") || !strings.Contains(low, "playresy:") {
		return fmt.Errorf("invalid ASS: missing `PlayResX: 1080` / `PlayResY: 1920` — call read_file(\"skills/video_editing.md\")")
	}
	if !strings.Contains(low, "[events]") || !strings.Contains(low, "dialogue:") {
		return fmt.Errorf("invalid ASS: missing `[Events]` or `Dialogue:` line — call read_file(\"skills/video_editing.md\") and copy its complete ASS template")
	}
	var fmtCols []string
	inStyles := false
	hasStyle := false
	for _, rawLine := range strings.Split(content, "\n") {
		line := strings.TrimSpace(rawLine)
		if strings.HasPrefix(line, "[") {
			inStyles = strings.EqualFold(line, "[V4+ Styles]")
			continue
		}
		if !inStyles {
			continue
		}
		if strings.HasPrefix(line, "Format:") {
			fmtCols = nil
			for _, c := range strings.Split(strings.TrimPrefix(line, "Format:"), ",") {
				fmtCols = append(fmtCols, strings.ToLower(strings.TrimSpace(c)))
			}
			hasBorderStyle := false
			for _, c := range fmtCols {
				if c == "borderstyle" {
					hasBorderStyle = true
				}
			}
			if !hasBorderStyle {
				return fmt.Errorf("invalid ASS Format: missing `BorderStyle` column — call read_file(\"skills/video_editing.md\") and copy its exact 23-column Format line")
			}
		} else if strings.HasPrefix(line, "Style:") {
			hasStyle = true
			vals := strings.Split(strings.TrimPrefix(line, "Style:"), ",")
			if len(fmtCols) == 0 || len(vals) != len(fmtCols) {
				return fmt.Errorf("invalid ASS Style: expected %d columns matching Format, got %d — call read_file(\"skills/video_editing.md\")", len(fmtCols), len(vals))
			}
			for i, col := range fmtCols {
				v := strings.TrimSpace(vals[i])
				if (col == "scalex" || col == "scaley") && (v == "0" || v == "") {
					return fmt.Errorf("invalid ASS Style: %s=%q renders invisible text; set ScaleX/ScaleY=100", col, v)
				}
				if col == "alignment" && (len(v) != 1 || v[0] < '1' || v[0] > '9') {
					return fmt.Errorf("invalid ASS Style: Alignment=%q must be 1..9 (use 8 for upper-center) — call read_file(\"skills/video_editing.md\")", v)
				}
			}
		}
	}
	if !hasStyle {
		return fmt.Errorf("invalid ASS: missing `Style:` line under `[V4+ Styles]` — call read_file(\"skills/video_editing.md\")")
	}
	return nil
}

func writeFile(p string, content string, cwd string) (string, error) {
	target := resolvePath(p, cwd)
	if strings.EqualFold(filepath.Ext(target), ".ass") {
		if err := validateASS(content); err != nil {
			return "", err
		}
	}
	_ = os.MkdirAll(filepath.Dir(target), 0755)
	data := []byte(content)
	if strings.EqualFold(filepath.Ext(target), ".ps1") && !strings.HasPrefix(content, "\uFEFF") {
		data = append([]byte("\xEF\xBB\xBF"), data...)
	}
	if err := os.WriteFile(target, data, 0644); err != nil {
		return "", err
	}
	return fmt.Sprintf("Wrote %d bytes to %s", len(content), target), nil
}

func asciiNorm(s string) string {
	var b strings.Builder
	for _, r := range strings.ToLower(s) {
		if (r >= 'a' && r <= 'z') || (r >= '0' && r <= '9') {
			b.WriteRune(r)
		}
	}
	return b.String()
}

func renameFile(oldP string, newP string, cwd string) (string, error) {
	src := resolvePath(oldP, cwd)
	dst := resolvePath(newP, cwd)
	_ = os.MkdirAll(filepath.Dir(dst), 0755)
	if err := os.Rename(src, dst); err == nil {
		return fmt.Sprintf("Renamed %s -> %s", src, dst), nil
	}

	// Fallback: LLM may have mangled emojis/dashes (e.g. '🌴' -> '??', '–' -> '-').
	dir := filepath.Dir(src)
	base := filepath.Base(src)
	ext := strings.ToLower(filepath.Ext(base))
	idRe := regexp.MustCompile(`\[([A-Za-z0-9_-]{6,})\]`)
	wantID := ""
	if m := idRe.FindStringSubmatch(base); len(m) == 2 {
		wantID = m[1]
	}
	wantNorm := asciiNorm(strings.TrimSuffix(base, filepath.Ext(base)))

	if entries, err := os.ReadDir(dir); err == nil {
		for _, e := range entries {
			if e.IsDir() {
				continue
			}
			name := e.Name()
			if ext != "" && strings.ToLower(filepath.Ext(name)) != ext {
				continue
			}
			if wantID != "" && strings.Contains(name, "["+wantID+"]") {
				realSrc := filepath.Join(dir, name)
				if err := os.Rename(realSrc, dst); err == nil {
					return fmt.Sprintf("Renamed %s -> %s", realSrc, dst), nil
				}
			}
			if wantNorm != "" && asciiNorm(strings.TrimSuffix(name, filepath.Ext(name))) == wantNorm {
				realSrc := filepath.Join(dir, name)
				if err := os.Rename(realSrc, dst); err == nil {
					return fmt.Sprintf("Renamed %s -> %s", realSrc, dst), nil
				}
			}
		}
	}
	return "", fmt.Errorf("file not found: %s", src)
}

func auditVideoFrameMetrics(mediaPath string) string {
	ext := strings.ToLower(filepath.Ext(mediaPath))
	if ext == ".png" || ext == ".jpg" || ext == ".jpeg" {
		return ""
	}
	ff, err := exec.LookPath("ffmpeg")
	if err != nil {
		ff = "ffmpeg"
	}
	fp, err := exec.LookPath("ffprobe")
	w, h, vStreams := 0, 0, 0
	if err == nil {
		c := exec.Command(fp, "-v", "error", "-select_streams", "v:0", "-show_entries", "stream=width,height", "-of", "csv=p=0:s=x", mediaPath)
		c.SysProcAttr = &syscall.SysProcAttr{HideWindow: true, CreationFlags: 0x08000000}
		if out, err := c.Output(); err == nil {
			_, _ = fmt.Sscanf(strings.TrimSpace(string(out)), "%dx%d", &w, &h)
		}
		c2 := exec.Command(fp, "-v", "error", "-select_streams", "v", "-show_entries", "stream=index", "-of", "csv=p=0", mediaPath)
		c2.SysProcAttr = &syscall.SysProcAttr{HideWindow: true, CreationFlags: 0x08000000}
		if out2, err := c2.Output(); err == nil {
			for _, ln := range strings.Split(strings.TrimSpace(string(out2)), "\n") {
				if strings.TrimSpace(ln) != "" {
					vStreams++
				}
			}
		}
	}
	dur := probeDurationSec(mediaPath)
	tmp, err := os.MkdirTemp("", "clipper_audit_*")
	if err != nil {
		return ""
	}
	defer os.RemoveAll(tmp)
	measureFrame := func(framePath string) (int, int, int, int, bool) {
		f, err := os.Open(framePath)
		if err != nil {
			return 0, 0, 0, 0, false
		}
		defer f.Close()
		im, _, err := image.Decode(f)
		if err != nil {
			return 0, 0, 0, 0, false
		}
		b := im.Bounds()
		rowBar := func(y int) bool {
			var sum, cnt, maxL uint64
			for x := b.Min.X; x < b.Max.X; x += 4 {
				r, g, bl, _ := im.At(x, y).RGBA()
				luma := uint64((r*299+g*587+bl*114)/1000) >> 8
				sum += luma
				if luma > maxL {
					maxL = luma
				}
				cnt++
			}
			return cnt > 0 && (sum/cnt) < 8 && maxL < 16
		}
		topBlack, botBlack := 0, 0
		for y := b.Min.Y; y < b.Max.Y; y++ {
			if rowBar(y) {
				topBlack++
			} else {
				break
			}
		}
		for y := b.Max.Y - 1; y >= b.Min.Y; y-- {
			if rowBar(y) {
				botBlack++
			} else {
				break
			}
		}
		ih := max(1, b.Dy())
		return b.Dx(), b.Dy(), (topBlack * 100) / ih, (botBlack * 100) / ih, true
	}

	minTop, minBot := 101, 101
	samples := 0
	for i, frac := range []float64{0.15, 0.50, 0.85} {
		framePath := filepath.Join(tmp, fmt.Sprintf("f_%d.jpg", i))
		cmd := exec.Command(ff, "-nostdin", "-y", "-ss", fmt.Sprintf("%.2f", dur*frac), "-i", mediaPath, "-frames:v", "1", "-q:v", "3", framePath)
		cmd.SysProcAttr = &syscall.SysProcAttr{HideWindow: true, CreationFlags: 0x08000000}
		_ = cmd.Run()
		if fw, fh, tp, bp, ok := measureFrame(framePath); ok {
			if w == 0 {
				w, h = fw, fh
			}
			if tp < minTop {
				minTop = tp
			}
			if bp < minBot {
				minBot = bp
			}
			samples++
		}
	}
	if samples == 0 {
		return fmt.Sprintf("[PIXEL AUDIT: %dx%d dur=%.1fs]", w, h, dur)
	}
	if vStreams > 1 {
		return fmt.Sprintf("[PIXEL AUDIT: %dx%d, dur=%.1fs | MULTIPLE_VIDEO_STREAMS=%d -> FAIL: map a single filtered video + single audio stream (-map \"[v]\" -map 1:a:0) so output does not contain duplicate video tracks!]", w, h, dur, vStreams)
	}
	if minTop >= 5 || minBot >= 5 {
		keepPct := max(10, 100-minTop-minBot-2)
		yPct := min(minTop+1, 100-keepPct)
		return fmt.Sprintf("[PIXEL AUDIT: %dx%d, dur=%.1fs | BLACK_BARS_DETECTED: top=%d%% bottom=%d%% -> FAIL: strip black bars using crop=iw:ih*0.%02d:0:ih*0.%02d BEFORE scale=1080:1920:force_original_aspect_ratio=increase,crop=1080:1920 (or re-crop unpadded landscape source); NEVER use pad or decrease!]", w, h, dur, minTop, minBot, keepPct, yPct)
	}
	return fmt.Sprintf("[PIXEL AUDIT: %dx%d, dur=%.1fs | BLACK_BARS=NONE]", w, h, dur)
}

func probeDurationSec(mediaPath string) float64 {
	ff, err := exec.LookPath("ffmpeg")
	if err != nil {
		ff = "ffmpeg"
	}
	cmd := exec.Command(ff, "-nostdin", "-i", mediaPath)
	cmd.SysProcAttr = &syscall.SysProcAttr{HideWindow: true, CreationFlags: 0x08000000}
	out, _ := cmd.CombinedOutput()
	re := regexp.MustCompile(`Duration:\s*(\d+):(\d+):(\d+(?:\.\d+)?)`)
	if m := re.FindStringSubmatch(string(out)); len(m) == 4 {
		var h, mins int
		var secs float64
		_, _ = fmt.Sscanf(m[1], "%d", &h)
		_, _ = fmt.Sscanf(m[2], "%d", &mins)
		_, _ = fmt.Sscanf(m[3], "%f", &secs)
		d := float64(h*3600+mins*60) + secs
		if d > 0.5 {
			return d
		}
	}
	return 27.0
}

func buildContactSheetB64(mediaPath string) (string, error) {
	return buildContactSheetRangeB64(mediaPath, 0, 0)
}

func buildContactSheetRangeB64(mediaPath string, startSec, endSec float64) (string, error) {
	ext := strings.ToLower(filepath.Ext(mediaPath))
	if ext == ".png" || ext == ".jpg" || ext == ".jpeg" {
		raw, err := os.ReadFile(mediaPath)
		if err != nil {
			return "", err
		}
		return base64.StdEncoding.EncodeToString(raw), nil
	}

	tmp, err := os.MkdirTemp("", "clipper_vis_*")
	if err != nil {
		return "", err
	}
	defer os.RemoveAll(tmp)

	ff, err := exec.LookPath("ffmpeg")
	if err != nil {
		ff = "ffmpeg"
	}
	dur := probeDurationSec(mediaPath)
	lo, hi := 0.0, dur
	if startSec > 0 && startSec < dur {
		lo = startSec
	}
	if endSec > lo && endSec <= dur {
		hi = endSec
	}
	span := hi - lo
	if span <= 0.1 {
		lo, span = 0, dur
	}

	var imgs []image.Image
	for i := 0; i < 9; i++ {
		ts := lo + span*(float64(i)+0.5)/9.0
		fp := filepath.Join(tmp, fmt.Sprintf("f_%02d.jpg", i))
		label := fmt.Sprintf("%.1fs", ts)
		fontOpt := ""
		if _, err := os.Stat(`C:\Windows\Fonts\arial.ttf`); err == nil {
			fontOpt = `fontfile='C\:/Windows/Fonts/arial.ttf':`
		}
		vf := fmt.Sprintf("scale=380:-1,drawbox=x=6:y=6:w=96:h=28:color=black@0.8:t=fill,drawtext=%stext='%s':x=14:y=12:fontsize=18:fontcolor=yellow", fontOpt, label)
		cmd := exec.Command(ff, "-nostdin", "-y", "-ss", fmt.Sprintf("%.2f", ts), "-i", mediaPath, "-frames:v", "1", "-vf", vf, "-q:v", "3", fp)
		cmd.SysProcAttr = &syscall.SysProcAttr{HideWindow: true, CreationFlags: 0x08000000}
		_ = cmd.Run()
		if !func() bool { _, e := os.Stat(fp); return e == nil }() {
			// Fallback without drawtext if fontconfig is unavailable
			cmd2 := exec.Command(ff, "-nostdin", "-y", "-ss", fmt.Sprintf("%.2f", ts), "-i", mediaPath, "-frames:v", "1", "-vf", "scale=380:-1", "-q:v", "3", fp)
			cmd2.SysProcAttr = &syscall.SysProcAttr{HideWindow: true, CreationFlags: 0x08000000}
			_ = cmd2.Run()
		}
		if f, err := os.Open(fp); err == nil {
			if im, _, err := image.Decode(f); err == nil {
				imgs = append(imgs, im)
			}
			_ = f.Close()
		}
	}
	if len(imgs) == 0 {
		return "", fmt.Errorf("failed to extract video frames")
	}

	b0 := imgs[0].Bounds()
	cw, ch := b0.Dx(), b0.Dy()
	cols := 3
	rows := (len(imgs) + cols - 1) / cols
	sheet := image.NewRGBA(image.Rect(0, 0, cols*cw, rows*ch))
	draw.Draw(sheet, sheet.Bounds(), &image.Uniform{color.RGBA{18, 19, 22, 255}}, image.Point{}, draw.Src)

	for i, im := range imgs {
		r, c := i/cols, i%cols
		dst := image.Rect(c*cw, r*ch, (c+1)*cw, (r+1)*ch)
		draw.Draw(sheet, dst, im, im.Bounds().Min, draw.Src)
	}
	var buf bytes.Buffer
	if err := jpeg.Encode(&buf, sheet, &jpeg.Options{Quality: 85}); err != nil {
		return "", err
	}
	return base64.StdEncoding.EncodeToString(buf.Bytes()), nil
}

func generateVoice(text, voice, outWav, cwd string) (string, error) {
	keys := loadKeys()
	groqKey := keys["GROQ_API_KEY"]
	if groqKey == "" {
		return "", fmt.Errorf("GROQ_API_KEY not set")
	}
	if voice == "" {
		voice = "troy"
	}
	outPath := resolvePath(outWav, cwd)
	_ = os.MkdirAll(filepath.Dir(outPath), 0755)

	body, _ := json.Marshal(map[string]any{
		"model":           "canopylabs/orpheus-v1-english",
		"voice":           voice,
		"input":           text,
		"response_format": "wav",
	})
	req, _ := http.NewRequest("POST", "https://api.groq.com/openai/v1/audio/speech", bytes.NewReader(body))
	req.Header.Set("Authorization", "Bearer "+groqKey)
	req.Header.Set("Content-Type", "application/json")
	resp, err := (&http.Client{Timeout: 60 * time.Second}).Do(req)
	if err != nil {
		return "", err
	}
	defer resp.Body.Close()
	raw, _ := io.ReadAll(resp.Body)
	if resp.StatusCode >= 400 {
		return "", fmt.Errorf("orpheus TTS HTTP %d: %s", resp.StatusCode, string(raw))
	}
	if err := os.WriteFile(outPath, raw, 0644); err != nil {
		return "", err
	}
	return "Generated voiceover -> " + outPath, nil
}

func transcribeWords(audioPath, cwd string) (string, error) {
	keys := loadKeys()
	groqKey := keys["GROQ_API_KEY"]
	if groqKey == "" {
		return "", fmt.Errorf("GROQ_API_KEY not set")
	}
	target := resolvePath(audioPath, cwd)
	f, err := os.Open(target)
	if err != nil {
		return "", err
	}
	defer f.Close()

	var buf bytes.Buffer
	mw := multipart.NewWriter(&buf)
	_ = mw.WriteField("model", "whisper-large-v3-turbo")
	_ = mw.WriteField("response_format", "verbose_json")
	_ = mw.WriteField("timestamp_granularities[]", "word")
	fw, err := mw.CreateFormFile("file", filepath.Base(target))
	if err != nil {
		return "", err
	}
	_, _ = io.Copy(fw, f)
	_ = mw.Close()

	req, _ := http.NewRequest("POST", "https://api.groq.com/openai/v1/audio/transcriptions", &buf)
	req.Header.Set("Authorization", "Bearer "+groqKey)
	req.Header.Set("Content-Type", mw.FormDataContentType())
	resp, err := (&http.Client{Timeout: 90 * time.Second}).Do(req)
	if err != nil {
		return "", err
	}
	defer resp.Body.Close()
	raw, _ := io.ReadAll(resp.Body)
	return compactTail(string(raw), MaxOutputChars), nil
}

func executeTool(name string, args map[string]any, router *ModelRouter, cwd string) (string, error) {
	return executeToolWithContext(context.Background(), name, args, router, cwd, nil)
}

func executeToolWithContext(ctx context.Context, name string, args map[string]any, router *ModelRouter, cwd string, onOutput func(string)) (string, error) {
	str := func(k string) string {
		if v, ok := args[k].(string); ok {
			return strings.Trim(v, `"'`)
		}
		return ""
	}
	numF := func(k string) float64 {
		if v, ok := args[k].(float64); ok {
			return v
		}
		return 0
	}
	numI := func(k string) int {
		if v, ok := args[k].(float64); ok {
			return int(v)
		}
		return 0
	}
	switch name {
	case "shell":
		cmd := str("command")
		if cmd == "" {
			return "", fmt.Errorf("missing command")
		}
		timeout := 180
		if t := numI("timeout_sec"); t > 0 {
			timeout = t
		}
		res := runShellStream(ctx, cmd, timeout, cwd, onOutput)
		b, _ := json.Marshal(res)
		return string(b), nil
	case "list_files":
		p := str("path")
		if p == "" {
			p = "."
		}
		list, err := listFiles(p, cwd)
		if err != nil {
			return "", err
		}
		b, _ := json.Marshal(list)
		return string(b), nil
	case "search_files":
		p := str("path")
		if p == "" {
			p = "."
		}
		return searchFiles(str("query"), p, cwd)
	case "read_file":
		return readFileRange(str("path"), numI("start_line"), numI("end_line"), cwd)
	case "write_file":
		c, _ := args["content"].(string)
		return writeFile(str("path"), c, cwd)
	case "edit_file":
		t, _ := args["target"].(string)
		r, _ := args["replacement"].(string)
		return editFileTool(str("path"), t, r, cwd)
	case "rename_file":
		return renameFile(str("old_path"), str("new_path"), cwd)
	case "vision_inspect":
		p := map[string]any{
			"media_path":     str("media_path"),
			"question":       str("question"),
			"start_sec":      numF("start_sec"),
			"end_sec":        numF("end_sec"),
			"spec_path":      str("spec_path"),
			"edit_plan_path": str("edit_plan_path"),
		}
		if v, ok := args["draw_safe_zones"].(bool); ok {
			p["draw_safe_zones"] = v
		}
		return runPythonWorker(ctx, "qa_inspect", p, cwd, 120)
	case "generate_voice":
		out := str("output_wav")
		if out == "" {
			out = "voice.wav"
		}
		return runPythonWorker(ctx, "tts", map[string]any{
			"text":       str("text"),
			"voice":      str("voice"),
			"output_wav": out,
		}, cwd, 120)
	case "transcribe_words":
		return transcribeWords(str("audio_path"), cwd)
	case "compile_campaign_pdf":
		payload := map[string]any{
			"action":      "compile_campaign_pdf",
			"pdf_path":    str("pdf_path"),
			"output_spec": str("output_spec"),
		}
		return runPythonWorker(ctx, "campaign_pdf", payload, cwd, 120)
	case "validate_compliance":
		payload := map[string]any{
			"action":          "validate_compliance",
			"video_path":      str("video_path"),
			"spec_path":       str("spec_path"),
			"transcript_path": str("transcript_path"),
			"edit_plan_path":  str("edit_plan_path"),
			"overlay_texts":   args["overlay_texts"],
		}
		return runPythonWorker(ctx, "campaign_pdf", payload, cwd, 120)
	case "fetch_subtitles":
		return runPythonWorker(ctx, "subtitles", map[string]any{
			"url_or_query": str("url_or_query"),
			"output_txt":   str("output_txt"),
		}, cwd, 90)
	case "transcribe_media":
		return runPythonWorker(ctx, "transcribe", map[string]any{
			"media_path":  str("media_path"),
			"output_json": str("output_json"),
			"output_txt":  str("output_txt"),
		}, cwd, 600)
	case "analyze_transcript":
		return runPythonWorker(ctx, "director", map[string]any{
			"transcript_path":     str("transcript_path"),
			"spec_path":           str("spec_path"),
			"media_path":          str("media_path"),
			"focus":               str("focus"),
			"target_duration_sec": numF("target_duration_sec"),
			"output_plan":         str("output_plan"),
		}, cwd, 180)
	case "smart_reframe":
		return runPythonWorker(ctx, "smart_reframe", map[string]any{
			"video_path":              str("video_path"),
			"edit_plan_path":          str("edit_plan_path"),
			"start_sec":               numF("start_sec"),
			"end_sec":                 numF("end_sec"),
			"output_path":             str("output_path"),
			"split_screen_broll_path": str("split_screen_broll_path"),
			"spec_path":               str("spec_path"),
		}, cwd, 600)
	case "assemble_base_video":
		return runPythonWorker(ctx, "assemble_video", map[string]any{
			"edit_plan_path":  str("edit_plan_path"),
			"video_path":      str("video_path"),
			"transcript_path": str("transcript_path"),
			"bgm_path":        str("bgm_path"),
			"voiceover_path":  str("voiceover_path"),
			"spec_path":       str("spec_path"),
			"output_path":     str("output_path"),
		}, cwd, 600)
	case "render_motion_overlay":
		p := map[string]any{
			"base_video_path": str("base_video_path"),
			"edit_plan_path":  str("edit_plan_path"),
			"transcript_path": str("transcript_path"),
			"spec_path":       str("spec_path"),
			"quality":         str("quality"),
			"output_path":     str("output_path"),
		}
		if f := numI("fps"); f > 0 {
			p["fps"] = f
		}
		if v, ok := args["enable_captions"].(bool); ok {
			p["enable_captions"] = v
		}
		if v, ok := args["show_safe_guides"].(bool); ok {
			p["show_safe_guides"] = v
		}
		return runPythonWorker(ctx, "motion_overlay", p, cwd, 600)
	default:
		return "", fmt.Errorf("unknown tool: %s", name)
	}
}
