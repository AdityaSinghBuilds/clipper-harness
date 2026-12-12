package main

import (
	"fmt"
	"net"
	"net/http"
	"os"
	"strings"
	"syscall"

	webview2 "github.com/jchv/go-webview2"
)

func hideConsoleForGUI() {
	k32 := syscall.NewLazyDLL("kernel32.dll")
	free := k32.NewProc("FreeConsole")
	_, _, _ = free.Call()
}

func launchDesktop() {
	hideConsoleForGUI()

	ln, err := net.Listen("tcp", "127.0.0.1:0")
	if err != nil {
		os.Exit(1)
	}
	port := ln.Addr().(*net.TCPAddr).Port
	state := NewServerState()
	go func() {
		_ = http.Serve(ln, state.Handler())
	}()

	w := webview2.NewWithOptions(webview2.WebViewOptions{
		Debug:     false,
		AutoFocus: true,
		WindowOptions: webview2.WindowOptions{
			Title:  "Clipper",
			Width:  1280,
			Height: 820,
			Center: true,
		},
	})
	if w == nil {
		os.Exit(1)
	}
	defer w.Destroy()
	w.Navigate(fmt.Sprintf("http://127.0.0.1:%d", port))
	w.Run()
}

func main() {
	if len(os.Args) == 1 {
		launchDesktop()
		return
	}

	sub := strings.ToLower(os.Args[1])
	switch sub {
	case "debug":
		r := NewModelRouter()
		allOK := true
		for _, c := range runChecks(r) {
			ok, _ := c["ok"].(bool)
			if !ok {
				allOK = false
			}
			mark := "PASS"
			if !ok {
				mark = "FAIL"
			}
			fmt.Printf("%-12s %-5s %s\n", c["name"], mark, c["detail"])
		}
		if !allOK {
			os.Exit(1)
		}
	case "run":
		if len(os.Args) < 3 {
			fmt.Fprintln(os.Stderr, "Usage: clipper run \"<instruction>\"")
			os.Exit(1)
		}
		cwd, _ := os.Getwd()
		sess := NewAgentSession(cwd, NewModelRouter())
		reply, err := sess.RunTurn(strings.Join(os.Args[2:], " "), func(ev StreamEvent) {
			switch ev.Kind {
			case "thinking_start":
				fmt.Print("\n[thinking] ")
			case "thinking_delta":
				m, _ := ev.Data.(map[string]any)
				fmt.Print(m["delta"])
			case "thinking_end":
				fmt.Println()
			case "reply_start":
				fmt.Println()
			case "reply_delta":
				m, _ := ev.Data.(map[string]any)
				fmt.Print(m["delta"])
			case "reply_end":
				fmt.Println()
			case "tool_start":
				m, _ := ev.Data.(map[string]any)
				fmt.Printf("\n  * %s\n", m["tool"])
			case "tool_end":
				m, _ := ev.Data.(map[string]any)
				fmt.Printf("    ok=%v (%vms)\n", m["ok"], m["duration_ms"])
			}
		})
		if err != nil {
			fmt.Fprintln(os.Stderr, "Error:", err)
			os.Exit(1)
		}
		_ = reply
	default:
		fmt.Println("Usage:\n  clipper              Launch native desktop app\n  clipper debug        Check ffmpeg, ffprobe, yt-dlp, and API keys\n  clipper run \"...\"    Run a single instruction in current directory")
	}
}
