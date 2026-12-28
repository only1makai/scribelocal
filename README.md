# ScribeLocal

[![Windows tests](https://github.com/only1makai/scribelocal/actions/workflows/tests.yml/badge.svg?branch=main)](https://github.com/only1makai/scribelocal/actions/workflows/tests.yml)

ScribeLocal records a call or meeting on a Windows computer, writes the transcript on that computer, and uses Claude to turn the text into structured notes. The audio is never uploaded.

**Why I built it:** I take real client calls as a sales rep for Fresh Prints. I wanted notes that captured objections, budget signals and next steps, without sending recordings of my clients to another company's server.

It's a working tool that you install and run yourself. There's no hosted version and no demo video yet.

![The recording page, warning that one side of the call has been silent for 32 seconds](docs/screenshots/recording.png)

*The recording page, run with simulated audio devices. It's warning that nothing is coming through from the other side of the call.*

## What it does

- **Records both sides of a call**, your microphone and the computer's sound, as two separate tracks.
- **Transcribes on your computer** with [faster-whisper](https://github.com/SYSTRAN/faster-whisper), then merges the two tracks into one transcript and drops lines that both of them picked up.
- **Writes the notes with Claude:** a short summary, decisions, action items with owners, open questions, and moments worth replaying.
- **Changes focus with the conversation.** The sales call template looks for needs, objections, budget and timeline signals, and commitments. There are also templates for lectures, work shifts, club meetings and general use.
- **Helps during a call, if you want it to.** Live mode shows a rolling transcript and short suggestions in the terminal, and can use your own notes, such as a price sheet.

## How it works

```
microphone + computer sound
        ↓
transcription on your computer (faster-whisper)
        ↓
one merged transcript
        ↓   only text leaves the computer
Claude → structured notes
```

| Part | Built with |
|---|---|
| Recording | Python and WASAPI, the Windows audio system |
| Transcription | faster-whisper, running on the CPU |
| Notes and live suggestions | Claude API |
| Local web page | FastAPI |
| Tests | Python's `unittest`, run on Windows for every pull request |

## Decisions that shaped it

**Text can leave the computer, audio can't.** Transcribing on my own computer is slow, as the results below show, but it means a client's voice never goes to anyone else. [Privacy](#privacy) lists exactly what is sent and when.

**Two tracks instead of one.** Keeping the microphone and the computer's sound apart shows who was talking without having to guess from voices. The cost is that speakers can bleed into the microphone, so the same sentence can appear twice. The merge step compares timing and wording to remove those repeats.

**It never switches microphones quietly.** If the microphone you named isn't there, recording doesn't start, and it lists the ones it found. Recording from the wrong device is worse than not starting, because you only find out after the call.

**Problems show up during the call, not after.** Two class recordings came out with one side silent the whole way through. Now it warns you after 30 seconds without sound.

## What works and what's in progress

| | Status |
|---|---|
| Recording, transcripts, notes, live mode, local web page | Working |
| Picking the microphone and computer sound by name before each recording | In progress |
| Smaller audio files | Built, waiting on a real recording test |
| Demo video | Not recorded yet. [`demo/`](demo) has the made-up sales call it will use |
| Accuracy and speed on an hour-long call | Not measured yet |

The full list is in [ROADMAP.md](ROADMAP.md).

## Results so far

Each number comes from a different kind of test, so they aren't combined.

| Test | Result |
|---|---|
| Merging, on a scripted 24-turn call in the test suite | 24 of 24 turns correct, with 8 planted repeats and 2 false lines from silence removed |
| Merging, on real transcription of a computer-spoken version of that call | 46 repeats removed, leaving the same 24 turns |
| Speed, on one real 42.92-second recording | 56.86 seconds to transcribe on a CPU (1.32x realtime) |
| Cost, on that same recording | About $0.0045 for the notes (695 input and 164 output tokens, Claude Sonnet 4.6) |

The speed and cost come from my own computer. Transcribing took longer than the recording itself, and a longer call costs more.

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
 
ScribeLocal records the Windows default microphone and whatever plays through the default speakers. To use a different microphone, list them with `scribe devices`, then create a file called `config.local.yaml` next to `config.yaml` with part of its name:
 
```yaml
audio:
  mic_device: "Brio"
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

---

Built by Makai La Madrid, a Technology & Information Management student at UC Santa Cruz, with AI coding tools.
