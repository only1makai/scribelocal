# ScribeLocal
 
A local-first meeting and call recorder for Windows. It records and transcribes on your own machine, then sends the text to Claude for a summary — your audio never leaves your laptop.
 
## Why I built this
 
I take real client calls as a sales rep for Fresh Prints. I wanted notes that captured objections, budget signals, and next steps without depending on a SaaS tool that ships my client conversations to a third-party server. So I built one myself: mic + system audio capture, transcription that runs entirely locally, and a summarizer that only ever sees text — never the recording.
 
The sales-call use case is what got this built, and it's the flagship template here, but the underlying engine is general-purpose. It also handles lecture notes, work shifts, club meetings, and general meetings.
 
## How it works
 
1. **Record** — captures both microphone and system audio simultaneously (so it captures both sides of a call, not just your mic).
2. **Transcribe, locally** — runs on [faster-whisper](https://github.com/SYSTRAN/faster-whisper) on your machine. The audio is never uploaded.
3. **Summarize** — the transcript text is sent to Claude, which returns a summary structured according to whichever template you pick.
4. **Live "copilot" mode** (optional) — shows a rolling transcript and short suggestions in the terminal while the call is still happening. To do that it sends recent transcript text to Claude during the call (see [Privacy](#privacy)).

```
your mic + system audio → local transcription (faster-whisper) → [only text crosses this line] → Claude → structured summary
```
 
## Templates
 
| Template | Use case |
|---|---|
| **sales-call** (flagship) | Objections raised, budget/timeline signals, commitments made, next steps with an owner |
| class-lecture | Structured lecture notes |
| work-shift | Shift handoff notes |
| club-meeting | Meeting minutes format |
| general | Anything else |
 
The sales-call template is the most developed of the five, by design — it's built around what a merch/apparel sales rep actually needs to capture on a real call, not a generic "meeting notes" format.
 
## Demo
 
There is no demo video yet. [`demo/`](demo) has the fictional sales call it will use, and a script that turns it into audio with the built-in Windows voices.
 
## Performance
 
An automated test suite validates the merge logic against a scripted 24-turn call: all 24 turns reconcile correctly, with 8 synthetic cross-track duplicates and 2 silence artifacts correctly dropped. Run against real faster-whisper transcription output on a synthesized call, the same logic correctly resolved 46 cross-track duplicates down to the same 24 turns. On a live captured recording, a 42.92-second session transcribes in 56.86s (1.32x realtime) and summarizes for ~$0.0045 per call.
 
The timing and cost come from one 42.92-second recording on the author's own computer. 1.32x realtime means transcription took longer than the recording itself, and a longer call uses more tokens and costs more. Speed on another computer will differ.

| Metric | Value |
|---|---|
| Merge correctness (test suite) | 24/24 turns reconciled, 8 duplicates + 2 silence artifacts correctly dropped |
| Merge robustness (real transcription, synthetic call) | 46 cross-track duplicates correctly resolved to 24 turns |
| Real-world transcription time | 56.86s for a 42.92s recording (1.32x realtime), CPU, int8_float32 |
| Real-world summarization cost | ~$0.0045/call (695 input / 164 output tokens, Claude Sonnet 4.6) |
 
Transcription runs on your computer. The first run downloads the speech model, so it needs an internet connection.
 
## Install
 
You need Windows (recording uses WASAPI, the Windows audio system) and Python 3.11 or newer. In Command Prompt:
 
```
git clone https://github.com/only1makai/scribelocal
cd scribelocal
python -m venv .venv
.venv\Scripts\activate
pip install -e ".[transcribe,summarize,server]"
```
 
That gets you recording, local transcription, Claude-powered summarization, and the web UI (`scribe serve`).
 
Optional: add `diarize` for per-speaker labels within a single track (pulls in `pyannote.audio`, a heavier dependency, so it's opt-in):
 
```
pip install -e ".[transcribe,summarize,server,diarize]"
```
 
Running the test suite requires everything installed together — use the `test` extra rather than any partial combination:
 
```
pip install -e ".[test]"
python -m unittest discover tests
```
 
### Add your API key
 
Summaries and live suggestions use the Claude API, which is billed to your own Anthropic account. Create a key in the [Claude Console](https://platform.claude.com/), then:
 
```
copy .env.example .env
notepad .env
```
 
Replace `sk-ant-...` with your key. Git ignores `.env`. Recording and transcription work without a key.
 
### Choose your microphone
 
In the web UI (`scribe serve`), choose the microphone and the computer sound to record before you press Record. The choice is for that recording only. If you don't choose, ScribeLocal records the Windows default microphone and whatever plays through the default speakers.
 
`scribe record` and `scribe live` use the same defaults. To give them a different microphone, list them with `scribe devices`, then create a file called `config.local.yaml` next to `config.yaml` with part of its name:
 
```yaml
audio:
  mic_device: "Part of its name"
```
 
Anything in `config.local.yaml` overrides `config.yaml` on that computer only, and Git ignores it.
 
## Usage
 
```
scribe record --title my-call --template sales-call
# ... talk ...
# Ctrl+C to stop
 
scribe process my-call
```
 
`scribe record` prints the devices it is using, so check them before you start talking. Without an API key, add `--transcribe-only` to `scribe process`.
 
`scribe live` records the same way and also shows the live transcript and suggestions in the terminal. Add `--no-suggest` to keep the transcript and send nothing to Claude during the call, or `--context pricing.md` to ground suggestions in your own notes.
 
`scribe serve` runs a local web UI at http://127.0.0.1:8321 for recording, processing and reading past sessions. Live mode is not in the web UI.
 
## Privacy
 
- Audio is never uploaded. Recording and transcription happen on your computer.
- Summarizing sends the transcript text to Claude's API. `scribe process --transcribe-only` skips that step.
- `scribe live` also sends transcript text during the call: about the last 45 seconds, as often as every 8 seconds while people are talking, plus any files you attach with `--context`. `scribe live --no-suggest` turns this off.
- While `scribe serve` or `scribe watch` is running, audio you drop in the inbox folder is transcribed and its transcript is sent for a summary automatically. Set `inbox.summarize: false` to stop the summary step.
- No real client data, audio, or names appear anywhere in this repo or its demo materials.
 
## What's next
 
- Additional refinement of the four non-flagship templates
- Recording reliability and long sessions, in the order listed in [ROADMAP.md](ROADMAP.md)
