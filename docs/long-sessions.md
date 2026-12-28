# Long recordings

What limits a long call or lecture, where that comes from in the code, and what
has been tested.

| Step | Grows with length? | Why |
|---|---|---|
| Recording | Disk only: about 115 MB per hour per track | `audio/recorder.py` converts each buffer to 16 kHz mono and writes it to disk as it arrives |
| Live transcript | No | `live.max_backlog_seconds` caps the audio waiting per track |
| Loading the speech model | No | It loads before any audio is read, so it needs the same memory for one minute or two hours |
| Transcribing | Time only | `transcribe/blocks.py` hands Whisper at most ten minutes at a time |
| Speaker labels (`diarization.enabled`, off by default) | Not measured | pyannote is given the whole file |
| Summary | More API calls | Transcripts over `summarize.max_chunk_chars` are split |

**Maximum recording: about 37 hours.** A WAV file can't describe more than 4 GB
of audio, and a track takes 32,000 bytes a second. Past that point the writer
fails and that track stops growing; the audio up to then stays readable.

Recordings made before the switch to 16 kHz mono keep the format they were saved
in, about 690 MB per hour per track at 48 kHz stereo. They still process the
same way, and nothing converts or deletes them.

## If memory runs out

`scribe process` says so and prints a command that uses a smaller model for that
one run, such as `scribe process my-lecture --whisper-model small`. The
recording is not changed. Closing browsers and video calls first often helps.

## What has been measured

Simulated, on Linux with 4 CPU cores and 16 GB of RAM: 104 minutes, two 48 kHz
stereo tracks of computer-spoken conversation. The decoding, speech detection,
spectrogram and model-loading code is real. The model has the size and shape of
`medium` but random weights, and its words are placeholders.

| | Model loaded | Peak while transcribing |
|---|---|---|
| Whole file at once (before) | 1,624 MB | 5,158 MB |
| Ten-minute blocks (now) | 1,622 MB | 1,896 MB |

Not measured: transcription accuracy or speed on a long recording, and anything
on Windows. The longest verified real recording is still 42.92 seconds.
