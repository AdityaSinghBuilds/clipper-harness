"""Lightweight OpenCode-style interactive CLI session (no bot persona, no hardcoded modes)."""

from __future__ import annotations

import hashlib
import json
import time
from pathlib import Path
from typing import Any, Optional

from rich.console import Console
from rich.markdown import Markdown

from clipper.config import Settings, get_settings
from clipper.router import ClipperModelRouter
from clipper.tools import MAX_OUTPUT_CHARS, OPENAI_TOOLS, _compact_tail, execute_tool


def _sanitize_args(obj: Any) -> Any:
    if isinstance(obj, str):
        s = obj.strip()
        if len(s) >= 2 and ((s[0] == '"' and s[-1] == '"') or (s[0] == "'" and s[-1] == "'")):
            return s[1:-1]
        return obj
    if isinstance(obj, list):
        return [_sanitize_args(x) for x in obj]
    if isinstance(obj, dict):
        return {k: _sanitize_args(v) for k, v in obj.items()}
    return obj


def _tool_signature(name: str, args: dict[str, Any]) -> str:
    payload = json.dumps(args, sort_keys=True, ensure_ascii=False)
    return hashlib.sha256(f"{name}:{payload}".encode("utf-8")).hexdigest()


class CLISession:
    """Interactive terminal CLI session that obeys the user's exact intent directly."""

    def __init__(
        self,
        cwd: Optional[Path] = None,
        settings: Optional[Settings] = None,
        console: Optional[Console] = None,
    ) -> None:
        self.cwd = (cwd or Path.cwd()).resolve()
        self.settings = settings or get_settings()
        self.console = console or Console()
        self.router = ClipperModelRouter(settings=self.settings)
        self.seen_tool_calls: set[str] = set()
        self.messages: list[dict[str, Any]] = [self._system_msg()]

    def _system_msg(self) -> dict[str, str]:
        skills_dir = self.settings.skills_dir
        skills_list = sorted(p.name for p in skills_dir.glob("*.md")) if skills_dir.exists() else []
        return {
            "role": "system",
            "content": (
                f"You are a terminal CLI assistant running in {self.cwd}.\n"
                f"Skills directory: {skills_dir} ({skills_list}). Read a skill only when relevant.\n\n"
                "Rules:\n"
                "- Follow the user's exact request literally.\n"
                "- If the user asks to plan, explain, or analyze, ONLY read/inspect files and output the plan—do NOT run shell/write/generate_voice.\n"
                "- If the user asks to download, extract, crop, mix, or build, run only the required tools/commands, verify the output file exists, and stop.\n"
                "- Never force voiceover, subtitles, or video rendering unless requested.\n"
                "- Never repeat an identical tool call with identical arguments."
            ),
        }

    def reset(self) -> None:
        self.seen_tool_calls.clear()
        self.messages = [self._system_msg()]

    def set_model(self, model_spec: str) -> None:
        self.router.set_orchestrator_override(model_spec)

    async def run(self, prompt: str) -> str:
        self.messages.append({"role": "user", "content": prompt})
        active_tools = [t for t in OPENAI_TOOLS if t["function"]["name"] != "set_plan"]

        for _ in range(self.settings.max_agent_iterations):
            with self.console.status("[dim]Thinking...[/dim]", spinner="dots"):
                assistant_entry, _ = await self.router.stream_chat_with_tools(
                    messages=self.messages,
                    tools=active_tools,
                    role="orchestrator",
                    temperature=0.2,
                    max_tokens=4096,
                )
            self.messages.append(assistant_entry)
            tool_calls = assistant_entry.get("tool_calls") or []

            if not tool_calls:
                reply = (assistant_entry.get("content") or "").strip()
                if reply:
                    self.console.print()
                    self.console.print(Markdown(reply))
                    self.console.print()
                return reply

            for tc in tool_calls:
                fn_obj = tc.get("function", {})
                fn_name = fn_obj.get("name", "")
                try:
                    fn_args = _sanitize_args(json.loads(fn_obj.get("arguments") or "{}"))
                except json.JSONDecodeError:
                    fn_args = {}

                sig = _tool_signature(fn_name, fn_args)
                label = fn_args.get("command") or fn_args.get("path") or fn_args.get("media_path") or ""
                if len(str(label)) > 90:
                    label = str(label)[:87] + "..."

                if sig in self.seen_tool_calls:
                    tool_output = (
                        "ERROR: Duplicate tool call blocked. Inspect the previous stderr/output "
                        "and try a different command or approach."
                    )
                    self.console.print(f"  [yellow]skip[/yellow]  {fn_name} [dim](duplicate)[/dim]")
                else:
                    self.seen_tool_calls.add(sig)
                    t0 = time.perf_counter()
                    with self.console.status(f"[dim]{fn_name} {label}[/dim]", spinner="dots"):
                        try:
                            tool_output = await execute_tool(fn_name, fn_args, router=self.router, cwd=self.cwd)
                            ms = round((time.perf_counter() - t0) * 1000)
                            if fn_name == "shell":
                                parsed = json.loads(tool_output)
                                ec = parsed.get("exit_code")
                                mark = "[green]✓[/green]" if ec == 0 else "[red]✗[/red]"
                                self.console.print(f"  {mark} [bold]run[/bold]   [dim]{label}[/dim] [dim](exit {ec} · {ms}ms)[/dim]")
                                if ec != 0 and parsed.get("stderr"):
                                    self.console.print(f"    [red]{parsed['stderr'].strip()[:280]}[/red]")
                            else:
                                self.console.print(f"  [green]✓[/green] [bold]{fn_name}[/bold] [dim]{label} ({ms}ms)[/dim]")
                        except Exception as exc:
                            tool_output = f"ERROR executing {fn_name}: {exc}"
                            self.console.print(f"  [red]✗[/red] [bold]{fn_name}[/bold] [red]{exc}[/red]")

                self.messages.append({
                    "role": "tool",
                    "tool_call_id": tc.get("id", ""),
                    "name": fn_name,
                    "content": _compact_tail(tool_output, MAX_OUTPUT_CHARS),
                })

        return ""
