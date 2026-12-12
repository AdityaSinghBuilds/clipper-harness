# Voice Acting Skill (Orpheus Expressive TTS)

Load this skill via `read_file` ONLY when the user or brief explicitly asks for a voiceover. Never generate voiceover for music-only or silent-clip briefs.

## 1. Orpheus Inline Tags
Groq `canopylabs/orpheus-v1-english` supports natural inline emotion cues:
- `[excited]` — high-energy hook openers
- `[whisper]` — intimate / suspenseful beats
- `[gasp]` — dramatic reveal
- `[laugh]` / `[chuckle]` — conversational warmth

## 2. Chunking & Pacing
- Keep each `generate_voice` call concise; `generate_voice` auto-chunks text into `<= 180` char sentences and applies FFmpeg vocal mastering (`loudnorm=-14 LUFS`, silence trim).
- After generating `voice.wav`, run `transcribe_words("voice.wav")` ONLY if word-synced captions/subtitles are requested.
