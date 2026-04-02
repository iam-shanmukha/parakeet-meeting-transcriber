# Local Meeting Transcriber with Parakeet

This setup records a full local meeting audio track and transcribes it on the fly with `mlx-community/parakeet-tdt-0.6b-v2`, which is the Apple Silicon MLX conversion of NVIDIA's `nvidia/parakeet-tdt-0.6b-v2`.

After the final transcript is written, the script can also pass that transcript through a local Ollama model, defaulting to `gemma-gen-8k`, to generate cleaner meeting minutes.

## What this gives you

- A full WAV recording of the meeting.
- A rolling transcript that updates while the meeting is happening.
- A snapshot log of transcript state on every live update.
- A final transcript when you stop the script with `Ctrl+C`.
- A second-pass `meeting_minutes.txt` file generated locally through Ollama.
- A simple device picker on first run that saves your preferred input device.

Outputs are written into `recordings/YYYYMMDD_HHMMSS/`.

## What is already set up

- Python 3.12 virtualenv at `.venv/`
- MLX audio stack installed in that env
- `transcribe_meeting.py` as the main entrypoint
- `run_meeting_transcriber.sh` as the repo-local launcher

## Quick start

Run from the repo root:

```bash
./run_meeting_transcriber.sh
```

List devices:

```bash
./run_meeting_transcriber.sh --list-devices
```

If you want a one-word local alias on your machine, add this to your shell config:

```bash
alias meetrec="/absolute/path/to/parakeet-meeting-transcriber/run_meeting_transcriber.sh"
```

## One required macOS step for meeting audio

macOS does not let a normal app directly record system audio. To capture:

- Other peoples' voices from the meeting app
- Your own voice from the microphone

you need a virtual loopback driver such as `BlackHole 2ch`.

I could not finish that install from the terminal because macOS requires an admin password and a reboot for the package installer.

### Install BlackHole

Run this yourself in Terminal:

```bash
brew install --cask blackhole-2ch
```

Then reboot the Mac.

## Audio MIDI Setup configuration

After BlackHole is installed and the Mac is rebooted:

1. Open `Audio MIDI Setup`.
2. Create a `Multi-Output Device` containing:
   - `MacBook Pro Speakers`
   - `BlackHole 2ch`
3. Create an `Aggregate Device` containing:
   - `BlackHole 2ch`
   - `MacBook Pro Microphone`
4. In your meeting app, set:
   - Speaker/output device: `Multi-Output Device`
   - Microphone: your normal microphone or the aggregate input path you prefer
5. Run `./transcribe_meeting.py --list-devices`
6. Note the exact name of the aggregate input device from the list.
7. Start the recorder and select that aggregate device when prompted on the first run.

The key point is this:

- Meeting audio must be routed into `BlackHole 2ch`
- Your mic must also be present in the recorder input
- The script records the aggregate input device so both sources are captured

## Usage

List devices:

```bash
./run_meeting_transcriber.sh --list-devices
```

Start a meeting capture:

```bash
./run_meeting_transcriber.sh
```

Watch the live transcript in another terminal:

```bash
tail -f recordings/<session-folder>/transcript_live.txt
```

Watch the checkpoint stream in another terminal:

```bash
tail -f recordings/<session-folder>/transcript_snapshots.jsonl
```

Optional explicit device:

```bash
./run_meeting_transcriber.sh --device "Meeting Aggregate"
```

Optional tuning:

```bash
./run_meeting_transcriber.sh --chunk-seconds 8 --overlap-seconds 1.5
```

Use a specific local Ollama model for the minutes pass:

```bash
./run_meeting_transcriber.sh --ollama-model gemma-gen-8k
```

Create the default `gemma-gen-8k` Ollama model locally:

```bash
cat > ~/Modelfile-gen-gemma <<'EOF'
FROM gemma3:12b
PARAMETER num_ctx 8192
PARAMETER num_predict -1
SYSTEM "You are a helpful assistant. Respond in plain conversational text. Avoid excessive bullet points, headers, and markdown formatting unless specifically asked."
EOF

ollama create gemma-gen-8k -f ~/Modelfile-gen-gemma
```

You can verify it with:

```bash
ollama show gemma-gen-8k
```

That custom model is based on `gemma3:12b` and overrides the generation context to `8192` tokens for the meeting-minutes pass.

Disable the Ollama minutes pass:

```bash
./run_meeting_transcriber.sh --disable-ollama-minutes
```

Rewrite an existing final transcript into meeting minutes:

```bash
./run_meeting_transcriber.sh --rewrite-transcript recordings/<session-folder>/transcript_final.txt
```

Write rewritten minutes to a custom path:

```bash
./run_meeting_transcriber.sh --rewrite-transcript recordings/<session-folder>/transcript_final.txt --minutes-output recordings/<session-folder>/minutes_custom.md
```

Stop recording with `Ctrl+C`.

## Saved files

Each meeting directory includes:

- `meeting.wav`
- `transcript_live.txt`
- `transcript_live.json`
- `transcript_snapshots.jsonl`
- `transcript_final.txt`
- `transcript_final.json`
- `meeting_minutes.txt`
- `meeting_minutes.json`

## Notes

- The first model load will download the Parakeet MLX weights from Hugging Face.
- The live transcript now updates in smaller chunks and snapshots every update to `transcript_snapshots.jsonl`.
- On stop, the script also runs a full-file retranscription pass to improve completeness of the final transcript.
- If Ollama is installed and running, the final transcript is chunked and passed through `gemma-gen-8k` to produce more meaningful meeting minutes.
- Speaker diarization is not included here. This setup captures all voices into one transcript.
- If you only choose `MacBook Pro Microphone`, you will not capture remote participants. Use the aggregate device after BlackHole is installed.

## Buy Me a Chai

If this project saves you time, buy me a chai.

## Credits

- NVIDIA for the original Parakeet ASR model family.
- MLX Community for the Apple Silicon MLX-converted `parakeet-tdt-0.6b-v2` model.
- `senstella/parakeet-mlx` for focused Parakeet-on-MLX work and examples.
- `mlx-audio` for the MLX speech/audio runtime used by this implementation.
