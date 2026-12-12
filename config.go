package main

import (
	"encoding/json"
	"os"
	"path/filepath"
	"strings"
)

var APIKeyNames = []string{"GROQ_API_KEY", "GEMINI_API_KEY", "NVIDIA_API_KEY"}

func homeClipperDir() string {
	h, err := os.UserHomeDir()
	if err != nil {
		h = "."
	}
	d := filepath.Join(h, ".clipper")
	_ = os.MkdirAll(d, 0755)
	return d
}

func runsDir() string {
	d := filepath.Join(homeClipperDir(), "runs")
	_ = os.MkdirAll(d, 0755)
	return d
}

func sessionsDir() string {
	d := filepath.Join(homeClipperDir(), "sessions")
	_ = os.MkdirAll(d, 0755)
	return d
}

func skillsDir() string {
	if cwd, err := os.Getwd(); err == nil {
		local := filepath.Join(cwd, "skills")
		if info, err := os.Stat(local); err == nil && info.IsDir() {
			return local
		}
	}
	if exe, err := os.Executable(); err == nil {
		beside := filepath.Join(filepath.Dir(exe), "skills")
		if info, err := os.Stat(beside); err == nil && info.IsDir() {
			return beside
		}
	}
	return filepath.Join(homeClipperDir(), "skills")
}

func credentialsFile() string {
	return filepath.Join(homeClipperDir(), "credentials.json")
}

func loadKeys() map[string]string {
	out := map[string]string{}
	if raw, err := os.ReadFile(credentialsFile()); err == nil {
		var m map[string]string
		if json.Unmarshal(raw, &m) == nil {
			for _, k := range APIKeyNames {
				if v := strings.TrimSpace(m[k]); v != "" {
					out[k] = v
				}
			}
		}
	}
	if raw, err := os.ReadFile(".env"); err == nil {
		for _, line := range strings.Split(string(raw), "\n") {
			line = strings.TrimSpace(line)
			if line == "" || strings.HasPrefix(line, "#") {
				continue
			}
			if idx := strings.IndexByte(line, '='); idx > 0 {
				k := strings.TrimSpace(line[:idx])
				v := strings.Trim(strings.TrimSpace(line[idx+1:]), `"'`)
				for _, ak := range APIKeyNames {
					if k == ak && v != "" {
						out[k] = v
					}
				}
			}
		}
	}
	for _, k := range APIKeyNames {
		if v := strings.TrimSpace(os.Getenv(k)); v != "" {
			out[k] = v
		}
	}
	return out
}

func maskKey(val string) string {
	v := strings.TrimSpace(val)
	if len(v) <= 8 {
		return strings.Repeat("*", len(v))
	}
	return v[:4] + "••••" + v[len(v)-4:]
}

func saveKeys(updates map[string]string) map[string]string {
	merged := loadKeys()
	for k, v := range updates {
		v = strings.TrimSpace(v)
		if v != "" {
			for _, ak := range APIKeyNames {
				if k == ak {
					merged[k] = v
				}
			}
		}
	}
	if b, err := json.MarshalIndent(merged, "", "  "); err == nil {
		_ = os.WriteFile(credentialsFile(), b, 0600)
	}

	var lines []string
	if raw, err := os.ReadFile(".env"); err == nil {
		for _, line := range strings.Split(string(raw), "\n") {
			t := strings.TrimSpace(line)
			skip := false
			for _, ak := range APIKeyNames {
				if strings.HasPrefix(t, ak+"=") {
					skip = true
					break
				}
			}
			if !skip && t != "" {
				lines = append(lines, line)
			}
		}
	}
	for _, ak := range APIKeyNames {
		if v, ok := merged[ak]; ok && v != "" {
			lines = append(lines, ak+"="+v)
		}
	}
	_ = os.WriteFile(".env", []byte(strings.Join(lines, "\n")+"\n"), 0600)

	masked := map[string]string{}
	for _, ak := range APIKeyNames {
		if v := merged[ak]; v != "" {
			masked[ak] = maskKey(v)
		} else {
			masked[ak] = ""
		}
	}
	return masked
}
