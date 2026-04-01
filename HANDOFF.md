# Parakeet Meeting Transcriber Handoff

## User Goal

Set up a fully local meeting recorder + transcript workflow on a Mac laptop using NVIDIA Parakeet, with a single command to run, and with capture of:

- the user's own voice
- other participants' voices during meetings

The original requested model was:

- `https://huggingface.co/nvidia/parakeet-tdt-0.6b-v2`

Because the machine is Apple Silicon, the actual runtime path used was the MLX conversion:

- `mlx-community/parakeet-tdt-0.6b-v2`

## Machine / Environment

Observed during setup:

- macOS on Apple Silicon
- `M1 Pro`
- 16 GB RAM
- Homebrew installed
- `ffmpeg` installed

Repo path:

- `/Users/vishnu/github/parakeet`

## What Was Implemented

### Files created

- [transcribe_meeting.py](/Users/vishnu/github/parakeet/transcribe_meeting.py)
- [run_meeting_transcriber.sh](/Users/vishnu/github/parakeet/run_meeting_transcriber.sh)
- [README.md](/Users/vishnu/github/parakeet/README.md)
- [meeting_config.json](/Users/vishnu/github/parakeet/meeting_config.json)

### Shell alias added

Added to:

- [~/.zshrc](/Users/vishnu/.zshrc)

Alias:

```bash
alias meetrec="/Users/vishnu/github/parakeet/run_meeting_transcriber.sh"
```

## Current Behavior

### Main command

```bash
meetrec
```

### What the script does

- records meeting audio to `recordings/<timestamp>/meeting.wav`
- writes a rolling live transcript:
  - `transcript_live.txt`
  - `transcript_live.json`
- writes transcript checkpoints:
  - `transcript_snapshots.jsonl`
- on stop, writes:
  - `transcript_final.txt`
  - `transcript_final.json`
- supports `Ctrl+C` to stop

### Default device now

Saved in config:

- `MacBook Pro Microphone`

The user explicitly preferred the simple path:

- use `MacBook Pro Microphone`
- use MacBook speakers for meeting output
- let the mic hear both local speech and remote participants from the speakers

The user said this simple mode works, while the aggregate-device path was unreliable for them.

## Important User Feedback

### What worked

This command worked:

```bash
meetrec --device "MacBook Pro Microphone"
```

User said:

- mic input was being captured
- this simpler mode felt closer to how Notion works for them

### What did not work reliably

- aggregate input routing
- system/meeting capture through macOS aggregate setup
- in some runs the environment reported no input devices

There was also a period where the mic signal was too low.

Observed live panel numbers from the user:

- `Input RMS: 0.01910`
- `Input Peak: 0.05255`
- `Applied Gain: 8.00x`

Interpretation at that time:

- the software gain path was working
- raw mic signal was still weak upstream

## Notion / VoiceInk Discussion

The user asked why apps like Notion seem to capture all voices without extra routing.

Working conclusion for this user:

- they may simply be using the built-in mic while meeting audio plays through laptop speakers
- for this user's practical goal, direct speaker + mic capture is simpler than aggregate-device/system-audio capture

The user preferred that simpler approach.

## Parakeet Backend Discussion

The user later asked why `senstella/parakeet-mlx` was not used:

- `https://github.com/senstella/parakeet-mlx`

Answer given:

- initial implementation used `mlx-audio` because it gave a faster verified path to a working Parakeet backend on this Mac
- it successfully loaded `mlx-community/parakeet-tdt-0.6b-v2`
- the priority was end-to-end meeting recording, not just file transcription

The user then asked not to change code at that point.

This is important for the next session:

- do not assume the user wants a backend swap immediately
- if proposing `parakeet-mlx`, ask before changing implementation

## Relevant Decisions Made

### 1. Apple Silicon runtime

Did not use NVIDIA NeMo runtime directly because:

- original NVIDIA path is Linux / NVIDIA GPU oriented
- poor fit for this Mac

Used MLX-compatible Parakeet model instead.

### 2. Simplicity over perfect routing

Initially attempted a more advanced macOS loopback / aggregate path using BlackHole.

That path introduced friction:

- install complexity
- reboot
- aggregate routing issues
- user dissatisfaction

User preference shifted clearly to:

- keep it simple
- built-in mic only
- rely on speakers + mic for all voices

### 3. Live transcript semantics

Explained clearly that this is:

- rolling near-live chunk transcription

Not:

- true frame-by-frame microphone-native streaming ASR

To reduce loss risk, the implementation added:

- smaller chunking
- overlap
- checkpoint snapshots
- final full-file retranscription pass on stop

## Current Config

Current file:

- [meeting_config.json](/Users/vishnu/github/parakeet/meeting_config.json)

Current values at handoff:

```json
{
  "input_device": "MacBook Pro Microphone",
  "model": "mlx-community/parakeet-tdt-0.6b-v2",
  "chunk_seconds": 3.0,
  "overlap_seconds": 0.75,
  "target_sample_rate": 16000,
  "output_dir": "recordings",
  "channels": null,
  "full_retranscribe_on_stop": true,
  "input_gain": 3.0,
  "auto_gain_target_peak": 0.35,
  "max_auto_gain": 8.0
}
```

## Known Issues / Caveats

### 1. Device visibility can be inconsistent

At different times:

- some runs listed the built-in mic correctly
- some runs reported `No input devices found`

Likely causes discussed:

- macOS microphone permission for the terminal app
- unstable Audio MIDI state
- different shell/app contexts

### 2. Low mic level

Built-in mic capture worked, but level could be quiet.

Software gain was added to compensate, but the user was already signaling that the setup felt too complicated.

### 3. Aggregate path not reliable enough for this user

Even if technically possible, it is not the preferred path right now.

### 4. `~/.zshrc` was modified

This matters because future sessions should know:

- alias already exists
- no need to add it again unless user asks

## Validation Performed

Over the session, these were validated:

- Python environment created in `.venv`
- `mlx-audio` installed
- Parakeet MLX model loaded successfully
- script compiled
- launcher script worked
- alias worked in `zsh`
- dry runs created output folders and WAV/transcript files
- built-in mic path produced non-silent WAV recordings

## Commands the User Can Already Run

### Start recorder

```bash
meetrec
```

### Override device manually

```bash
meetrec --device "MacBook Pro Microphone"
```

### List devices

```bash
meetrec --list-devices
```

### Watch live transcript

```bash
tail -f "$(ls -td /Users/vishnu/github/parakeet/recordings/* | head -1)/transcript_live.txt"
```

## Recommended Starting Point For Next Session

The next session should start from this user preference:

- keep the simple mic-only workflow
- do not reintroduce BlackHole / aggregate complexity unless the user explicitly asks
- do not change code immediately just because `parakeet-mlx` might be cleaner

Best first move in next session:

1. Ask whether the goal is now:
   - improve transcript quality in the current simple mic-only flow
   - swap backend from `mlx-audio` to `parakeet-mlx`
   - improve UX only
2. If staying with current flow, focus on:
   - transcription quality
   - live responsiveness
   - less noisy gain handling
3. If switching backend, preserve:
   - `meetrec`
   - file outputs
   - current user workflow

## User Constraint To Respect

Near the end, the user explicitly said:

- `do not change any code`

That instruction applied in the context of the `parakeet-mlx` discussion. Future work should not assume permission to refactor unless the user asks again.
