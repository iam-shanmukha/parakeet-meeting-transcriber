#!/Users/vishnu/github/parakeet/.venv/bin/python
from __future__ import annotations

import argparse
import json
import os
import queue
import signal
import shutil
import subprocess
import sys
import threading
import time
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
import sounddevice as sd
import soundfile as sf
from rich.console import Console
from rich.live import Live
from rich.panel import Panel
from rich.text import Text


DEFAULT_MODEL = "mlx-community/parakeet-tdt-0.6b-v2"
DEFAULT_OLLAMA_MODEL = "gemma-gen-8k"
DEFAULT_CONFIG_PATH = Path("meeting_config.json")
DEFAULT_OUTPUT_DIR = Path("recordings")
CONSOLE = Console()


@dataclass
class AppConfig:
    input_device: str | int | None = None
    model: str = DEFAULT_MODEL
    chunk_seconds: float = 3.0
    overlap_seconds: float = 0.75
    target_sample_rate: int = 16000
    output_dir: str = str(DEFAULT_OUTPUT_DIR)
    channels: int | None = None
    full_retranscribe_on_stop: bool = True
    input_gain: float = 3.0
    auto_gain_target_peak: float = 0.35
    max_auto_gain: float = 8.0
    ollama_minutes_enabled: bool = True
    ollama_model: str = DEFAULT_OLLAMA_MODEL
    ollama_timeout_seconds: int = 180


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Record a meeting locally and transcribe it with Parakeet on the fly."
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=DEFAULT_CONFIG_PATH,
        help="Path to the JSON config file.",
    )
    parser.add_argument(
        "--list-devices",
        action="store_true",
        help="List audio devices and exit.",
    )
    parser.add_argument(
        "--device",
        default=None,
        help="Input device name or numeric index to use.",
    )
    parser.add_argument(
        "--model",
        default=None,
        help="MLX model repo or local path. Defaults to mlx-community/parakeet-tdt-0.6b-v2.",
    )
    parser.add_argument(
        "--chunk-seconds",
        type=float,
        default=None,
        help="Chunk size for rolling transcription.",
    )
    parser.add_argument(
        "--overlap-seconds",
        type=float,
        default=None,
        help="Overlap between rolling chunks.",
    )
    parser.add_argument(
        "--sample-rate",
        type=int,
        default=None,
        help="Model input sample rate after resampling. Defaults to 16000.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="Root directory for meeting recordings and transcripts.",
    )
    parser.add_argument(
        "--input-gain",
        type=float,
        default=None,
        help="Base microphone gain before writing/transcribing. Default: 3.0",
    )
    parser.add_argument(
        "--ollama-model",
        default=None,
        help=f"Local Ollama model used to rewrite the transcript into meeting minutes. Default: {DEFAULT_OLLAMA_MODEL}.",
    )
    parser.add_argument(
        "--ollama-timeout",
        type=int,
        default=None,
        help="Timeout in seconds for each Ollama generation call.",
    )
    parser.add_argument(
        "--disable-ollama-minutes",
        action="store_true",
        help="Skip the Ollama post-processing step that generates meeting minutes.",
    )
    parser.add_argument(
        "--rewrite-transcript",
        type=Path,
        default=None,
        help="Rewrite an existing transcript text file into meeting minutes using the local Ollama model.",
    )
    parser.add_argument(
        "--minutes-output",
        type=Path,
        default=None,
        help="Optional output path for the rewritten meeting minutes text file.",
    )
    return parser.parse_args()


def list_input_devices() -> list[dict[str, Any]]:
    devices = []
    for index, device in enumerate(sd.query_devices()):
        if int(device["max_input_channels"]) > 0:
            device_info = dict(device)
            device_info["index"] = index
            devices.append(device_info)
    return devices


def print_devices() -> None:
    devices = list_input_devices()
    if not devices:
        CONSOLE.print("[red]No input devices found.[/red]")
        CONSOLE.print(
            "[yellow]Check macOS microphone permission for Terminal/iTerm and verify your Aggregate Device still exists in Audio MIDI Setup.[/yellow]"
        )
        return

    CONSOLE.print("[bold]Available input devices[/bold]")
    for device in devices:
        CONSOLE.print(
            f"[cyan]{device['index']}[/cyan]: {device['name']} "
            f"(channels={int(device['max_input_channels'])}, "
            f"default_sr={int(device['default_samplerate'])})"
        )


def load_config(path: Path) -> AppConfig:
    if not path.exists():
        return AppConfig()

    data = json.loads(path.read_text(encoding="utf-8"))
    return AppConfig(**data)


def save_config(path: Path, config: AppConfig) -> None:
    path.write_text(json.dumps(asdict(config), indent=2), encoding="utf-8")


def merge_cli_overrides(config: AppConfig, args: argparse.Namespace) -> AppConfig:
    if args.device is not None:
        config.input_device = maybe_parse_device_arg(args.device)
    if args.model is not None:
        config.model = args.model
    if args.chunk_seconds is not None:
        config.chunk_seconds = args.chunk_seconds
    if args.overlap_seconds is not None:
        config.overlap_seconds = args.overlap_seconds
    if args.sample_rate is not None:
        config.target_sample_rate = args.sample_rate
    if args.output_dir is not None:
        config.output_dir = str(args.output_dir)
    if args.input_gain is not None:
        config.input_gain = args.input_gain
    if args.ollama_model is not None:
        config.ollama_model = args.ollama_model
    if args.ollama_timeout is not None:
        config.ollama_timeout_seconds = args.ollama_timeout
    if args.disable_ollama_minutes:
        config.ollama_minutes_enabled = False
    return config


def maybe_parse_device_arg(value: str) -> str | int:
    try:
        return int(value)
    except ValueError:
        return value


def resolve_input_device(config_path: Path, config: AppConfig) -> tuple[int | str, dict[str, Any]]:
    devices = list_input_devices()
    if not devices:
        raise RuntimeError("No input devices are available.")

    if config.input_device is not None:
        resolved = find_device(config.input_device)
        if resolved is not None:
            return config.input_device, resolved
        CONSOLE.print(
            f"[yellow]Configured device {config.input_device!r} was not found. Re-selecting.[/yellow]"
        )

    print_devices()
    choice = input("Choose the input device index to record from: ").strip()
    if not choice:
        raise RuntimeError("No input device was selected.")

    config.input_device = maybe_parse_device_arg(choice)
    resolved = find_device(config.input_device)
    if resolved is None:
        raise RuntimeError(f"Input device {config.input_device!r} was not found.")

    save_config(config_path, config)
    return config.input_device, resolved


def find_device(device: int | str) -> dict[str, Any] | None:
    for info in list_input_devices():
        if isinstance(device, int) and info["index"] == device:
            return info
        if isinstance(device, str) and info["name"] == device:
            return info
    return None


def format_seconds(seconds: float) -> str:
    total_ms = int(round(seconds * 1000))
    hrs, rem = divmod(total_ms, 3_600_000)
    mins, rem = divmod(rem, 60_000)
    secs, ms = divmod(rem, 1000)
    return f"{hrs:02d}:{mins:02d}:{secs:02d}.{ms:03d}"


def chunk_to_mono(audio: np.ndarray) -> np.ndarray:
    if audio.ndim == 1:
        mono = audio
    else:
        mono = audio.mean(axis=1)
    return np.ascontiguousarray(mono.astype(np.float32))


def resample_audio(audio: np.ndarray, src_rate: int, dst_rate: int) -> np.ndarray:
    if src_rate == dst_rate:
        return audio
    import librosa

    return librosa.resample(audio, orig_sr=src_rate, target_sr=dst_rate)


def render_status(
    text: str,
    output_dir: Path,
    elapsed: float,
    transcript_len: int,
    input_rms: float,
    input_peak: float,
    silent_for_seconds: float,
    applied_gain: float,
) -> Panel:
    body = Text()
    body.append(f"Output: {output_dir}\n", style="cyan")
    body.append(f"Elapsed: {format_seconds(elapsed)}\n", style="green")
    body.append(f"Transcript chars: {transcript_len}\n", style="magenta")
    body.append(f"Input RMS: {input_rms:.5f}\n", style="yellow")
    body.append(f"Input Peak: {input_peak:.5f}\n", style="yellow")
    body.append(f"Applied Gain: {applied_gain:.2f}x\n", style="yellow")
    if silent_for_seconds >= 5.0:
        body.append(
            f"No usable input signal for {silent_for_seconds:.1f}s\n",
            style="bold red",
        )
    body.append("\n")
    body.append(text[-1800:] if text else "Listening...", style="white")
    return Panel(body, title="Meeting Transcriber", border_style="blue")


def atomic_write_text(path: Path, content: str) -> None:
    tmp_path = path.with_suffix(path.suffix + ".tmp")
    tmp_path.write_text(content, encoding="utf-8")
    os.replace(tmp_path, path)


def split_text_for_llm(text: str, max_chars: int = 12_000, overlap_chars: int = 1_000) -> list[str]:
    cleaned = " ".join(text.split())
    if not cleaned:
        return []
    if len(cleaned) <= max_chars:
        return [cleaned]

    chunks: list[str] = []
    start = 0
    text_length = len(cleaned)
    while start < text_length:
        end = min(text_length, start + max_chars)
        if end < text_length:
            split_at = cleaned.rfind(" ", start + max_chars // 2, end)
            if split_at > start:
                end = split_at
        chunks.append(cleaned[start:end].strip())
        if end >= text_length:
            break
        start = max(0, end - overlap_chars)
    return [chunk for chunk in chunks if chunk]


def run_ollama_prompt(prompt: str, model: str, timeout_seconds: int) -> str:
    ollama_bin = shutil.which("ollama")
    if not ollama_bin:
        raise RuntimeError("The `ollama` CLI was not found on PATH.")

    try:
        result = subprocess.run(
            [ollama_bin, "run", model],
            input=prompt,
            capture_output=True,
            text=True,
            check=True,
            timeout=timeout_seconds,
        )
    except subprocess.TimeoutExpired as exc:
        raise RuntimeError(
            f"Ollama timed out after {timeout_seconds}s while using model {model!r}."
        ) from exc
    except subprocess.CalledProcessError as exc:
        stderr = exc.stderr.strip() or exc.stdout.strip() or "unknown Ollama error"
        raise RuntimeError(stderr) from exc

    output = result.stdout.strip()
    if not output:
        raise RuntimeError(f"Ollama returned an empty response for model {model!r}.")
    return output


def build_chunk_summary_prompt(transcript_chunk: str, chunk_index: int, total_chunks: int) -> str:
    return f"""You convert noisy speech-to-text output into factual meeting notes.

Rules:
- Use only details supported by the transcript chunk.
- Do not invent speakers, owners, deadlines, or decisions.
- If something is ambiguous, say "Unclear in transcript".
- Keep the output concise.

Return markdown with these sections:
## Summary
## Key Points
## Decisions
## Action Items
## Open Questions

This is chunk {chunk_index} of {total_chunks}.

Transcript chunk:
\"\"\"
{transcript_chunk}
\"\"\""""


def build_final_minutes_prompt(chunk_notes: str) -> str:
    return f"""You are preparing final meeting minutes from chunk-level notes.

Rules:
- Use only information found in the notes below.
- Merge duplicate points.
- Do not invent names, deadlines, or decisions.
- If owners or dates are missing, say "Not specified".
- Keep the final result useful and readable.

Return markdown with exactly these sections:
# Meeting Minutes
## Executive Summary
## Discussion Topics
## Decisions Made
## Action Items
## Risks and Blockers
## Open Questions

Chunk notes:
\"\"\"
{chunk_notes}
\"\"\""""


def generate_meeting_minutes(transcript_text: str, model: str, timeout_seconds: int) -> tuple[str, int]:
    chunks = split_text_for_llm(transcript_text)
    if not chunks:
        raise RuntimeError("Transcript is empty, so meeting minutes could not be generated.")

    chunk_outputs: list[str] = []
    total_chunks = len(chunks)
    for index, chunk in enumerate(chunks, start=1):
        CONSOLE.print(
            f"[green]Generating meeting notes chunk {index}/{total_chunks} with Ollama model[/green] {model}"
        )
        chunk_outputs.append(
            run_ollama_prompt(
                build_chunk_summary_prompt(chunk, index, total_chunks),
                model=model,
                timeout_seconds=timeout_seconds,
            )
        )

    chunk_notes = "\n\n".join(
        f"Chunk {index} notes:\n{notes}" for index, notes in enumerate(chunk_outputs, start=1)
    )

    CONSOLE.print(f"[green]Synthesizing final meeting minutes with Ollama model[/green] {model}")
    final_minutes = run_ollama_prompt(
        build_final_minutes_prompt(chunk_notes),
        model=model,
        timeout_seconds=timeout_seconds,
    )
    return final_minutes, total_chunks


def default_minutes_paths(transcript_path: Path, minutes_output: Path | None) -> tuple[Path, Path]:
    if minutes_output is not None:
        text_path = minutes_output
    elif transcript_path.name == "transcript_final.txt":
        text_path = transcript_path.with_name("meeting_minutes.txt")
    else:
        text_path = transcript_path.with_name(f"{transcript_path.stem}_meeting_minutes.txt")

    if text_path.suffix:
        json_path = text_path.with_suffix(".json")
    else:
        json_path = text_path.with_name(text_path.name + ".json")
    return text_path, json_path


def write_minutes_outputs(
    *,
    transcript_path: Path,
    minutes_text: str,
    minutes_chunk_count: int,
    model: str,
    minutes_txt_path: Path,
    minutes_json_path: Path,
    source_audio: Path | None = None,
) -> None:
    payload: dict[str, Any] = {
        "text": minutes_text,
        "source_transcript": str(transcript_path),
        "model": model,
        "chunk_count": minutes_chunk_count,
        "finished_at": datetime.now().isoformat(),
    }
    if source_audio is not None:
        payload["source_audio"] = str(source_audio)

    atomic_write_text(minutes_txt_path, minutes_text + "\n")
    atomic_write_text(
        minutes_json_path,
        json.dumps(payload, indent=2, ensure_ascii=False),
    )


def rewrite_existing_transcript(
    transcript_path: Path,
    *,
    model: str,
    timeout_seconds: int,
    minutes_output: Path | None,
) -> int:
    if not transcript_path.exists():
        raise RuntimeError(f"Transcript file was not found: {transcript_path}")
    if not transcript_path.is_file():
        raise RuntimeError(f"Transcript path is not a file: {transcript_path}")

    transcript_text = transcript_path.read_text(encoding="utf-8").strip()
    minutes_txt_path, minutes_json_path = default_minutes_paths(transcript_path, minutes_output)
    minutes_txt_path.parent.mkdir(parents=True, exist_ok=True)
    minutes_json_path.parent.mkdir(parents=True, exist_ok=True)

    CONSOLE.print(f"[green]Rewriting transcript:[/green] {transcript_path}")
    CONSOLE.print(f"[green]Meeting minutes model:[/green] {model}")
    minutes_text, minutes_chunk_count = generate_meeting_minutes(
        transcript_text=transcript_text,
        model=model,
        timeout_seconds=timeout_seconds,
    )
    write_minutes_outputs(
        transcript_path=transcript_path,
        minutes_text=minutes_text,
        minutes_chunk_count=minutes_chunk_count,
        model=model,
        minutes_txt_path=minutes_txt_path,
        minutes_json_path=minutes_json_path,
    )
    CONSOLE.print(f"[green]Meeting minutes:[/green] {minutes_txt_path}")
    return 0


def apply_input_gain(
    chunk: np.ndarray,
    *,
    base_gain: float,
    target_peak: float,
    max_auto_gain: float,
) -> tuple[np.ndarray, float]:
    if chunk.size == 0:
        return chunk, 1.0

    peak = float(np.max(np.abs(chunk)))
    effective_gain = max(base_gain, 1.0)
    if peak > 1e-5:
        effective_gain = min(max_auto_gain, max(effective_gain, target_peak / peak))

    boosted = np.clip(chunk * effective_gain, -1.0, 1.0).astype(np.float32, copy=False)
    return boosted, effective_gain


class Recorder:
    def __init__(
        self,
        device: int | str,
        device_info: dict[str, Any],
        output_path: Path,
        input_gain: float,
        auto_gain_target_peak: float,
        max_auto_gain: float,
    ):
        self.device = device
        self.sample_rate = int(device_info["default_samplerate"])
        self.channels = int(device_info["max_input_channels"])
        self.output_path = output_path
        self.input_gain = input_gain
        self.auto_gain_target_peak = auto_gain_target_peak
        self.max_auto_gain = max_auto_gain
        self.queue: queue.Queue[np.ndarray | None] = queue.Queue()
        self.buffer_lock = threading.Lock()
        self.audio_chunks: list[np.ndarray] = []
        self.stopped = threading.Event()
        self.stream: sd.InputStream | None = None
        self.writer_thread: threading.Thread | None = None
        self.sound_file: sf.SoundFile | None = None
        self.latest_rms = 0.0
        self.latest_peak = 0.0
        self.last_signal_at = time.time()
        self.latest_gain = 1.0

    def callback(self, indata: np.ndarray, frames: int, time_info: Any, status: sd.CallbackFlags) -> None:
        if status:
            CONSOLE.print(f"[yellow]Audio callback status:[/yellow] {status}")
        chunk = np.copy(indata).astype(np.float32, copy=False)
        chunk, gain = apply_input_gain(
            chunk,
            base_gain=self.input_gain,
            target_peak=self.auto_gain_target_peak,
            max_auto_gain=self.max_auto_gain,
        )
        self.latest_gain = gain
        mono = chunk_to_mono(chunk)
        self.latest_rms = float(np.sqrt(np.mean(np.square(mono)))) if mono.size else 0.0
        self.latest_peak = float(np.max(np.abs(mono))) if mono.size else 0.0
        if self.latest_peak > 0.001:
            self.last_signal_at = time.time()
        with self.buffer_lock:
            self.audio_chunks.append(chunk)
        self.queue.put(chunk)

    def start(self) -> None:
        self.output_path.parent.mkdir(parents=True, exist_ok=True)
        self.sound_file = sf.SoundFile(
            str(self.output_path),
            mode="w",
            samplerate=self.sample_rate,
            channels=self.channels,
            subtype="PCM_16",
        )
        self.writer_thread = threading.Thread(target=self._writer_loop, daemon=True)
        self.writer_thread.start()
        self.stream = sd.InputStream(
            samplerate=self.sample_rate,
            device=self.device,
            channels=self.channels,
            dtype="float32",
            callback=self.callback,
        )
        self.stream.start()

    def _writer_loop(self) -> None:
        assert self.sound_file is not None
        while True:
            item = self.queue.get()
            if item is None:
                break
            self.sound_file.write(item)
        self.sound_file.flush()
        self.sound_file.close()

    def snapshot(self) -> np.ndarray:
        with self.buffer_lock:
            if not self.audio_chunks:
                return np.zeros((0, self.channels), dtype=np.float32)
            return np.concatenate(self.audio_chunks, axis=0)

    def stop(self) -> None:
        if self.stopped.is_set():
            return
        self.stopped.set()
        if self.stream is not None:
            self.stream.stop()
            self.stream.close()
        self.queue.put(None)
        if self.writer_thread is not None:
            self.writer_thread.join()

    def input_levels(self) -> tuple[float, float, float]:
        return (
            self.latest_rms,
            self.latest_peak,
            max(0.0, time.time() - self.last_signal_at),
        )

    def current_gain(self) -> float:
        return self.latest_gain


class RollingTranscriber:
    def __init__(
        self,
        model_name: str,
        sample_rate: int,
        chunk_seconds: float,
        overlap_seconds: float,
        transcript_txt_path: Path,
        transcript_json_path: Path,
        transcript_snapshots_path: Path,
    ):
        if overlap_seconds >= chunk_seconds:
            raise ValueError("overlap_seconds must be smaller than chunk_seconds.")

        self.model_name = model_name
        self.sample_rate = sample_rate
        self.chunk_seconds = chunk_seconds
        self.overlap_seconds = overlap_seconds
        self.step_seconds = chunk_seconds - overlap_seconds
        self.transcript_txt_path = transcript_txt_path
        self.transcript_json_path = transcript_json_path
        self.transcript_snapshots_path = transcript_snapshots_path
        self.model = None
        self.all_tokens: list[Any] = []
        self.next_start_seconds = 0.0
        self.transcript_text = ""
        self.last_rendered_text = ""
        self.lock = threading.Lock()

    def load(self) -> None:
        CONSOLE.print(f"[cyan]Loading model:[/cyan] {self.model_name}")
        from mlx_audio.stt.utils import load_model

        self.model = load_model(self.model_name)

    def process_available_audio(self, audio: np.ndarray, source_rate: int, final: bool = False) -> None:
        if self.model is None:
            raise RuntimeError("Model is not loaded.")

        import mlx.core as mx
        from mlx_audio.stt.models.parakeet.alignment import (
            merge_longest_common_subsequence,
            merge_longest_contiguous,
        )

        total_duration = len(audio) / source_rate if len(audio) else 0.0
        while True:
            enough_audio = total_duration - self.next_start_seconds >= self.chunk_seconds
            remaining_audio = final and total_duration - self.next_start_seconds >= 1.0
            if not enough_audio and not remaining_audio:
                break

            chunk_end = min(self.next_start_seconds + self.chunk_seconds, total_duration)
            start_idx = int(self.next_start_seconds * source_rate)
            end_idx = int(chunk_end * source_rate)
            raw_chunk = audio[start_idx:end_idx]
            if len(raw_chunk) == 0:
                break

            mono = chunk_to_mono(raw_chunk)
            mono = resample_audio(mono, src_rate=source_rate, dst_rate=self.sample_rate)
            result = self.model.generate(mx.array(mono))

            chunk_tokens = []
            for sentence in result.sentences:
                for token in sentence.tokens:
                    token.start += self.next_start_seconds
                    token.end += self.next_start_seconds
                    chunk_tokens.append(token)

            if chunk_tokens:
                if self.all_tokens:
                    try:
                        self.all_tokens = merge_longest_contiguous(
                            self.all_tokens,
                            chunk_tokens,
                            overlap_duration=self.overlap_seconds,
                        )
                    except RuntimeError:
                        self.all_tokens = merge_longest_common_subsequence(
                            self.all_tokens,
                            chunk_tokens,
                            overlap_duration=self.overlap_seconds,
                        )
                else:
                    self.all_tokens = chunk_tokens

            self._persist()
            if final:
                self.next_start_seconds = chunk_end
            else:
                self.next_start_seconds += self.step_seconds

    def _persist(self) -> None:
        if not self.all_tokens:
            return

        from mlx_audio.stt.models.parakeet.alignment import (
            sentences_to_result,
            tokens_to_sentences,
        )

        result = sentences_to_result(tokens_to_sentences(self.all_tokens))
        text = result.text.strip()
        sentences = [
            {
                "text": sentence.text.strip(),
                "start": sentence.start,
                "end": sentence.end,
            }
            for sentence in result.sentences
        ]

        with self.lock:
            self.transcript_text = text
            self.last_rendered_text = text[-4000:]

        updated_at = datetime.now().isoformat()
        atomic_write_text(self.transcript_txt_path, text + "\n")
        atomic_write_text(
            self.transcript_json_path,
            json.dumps(
                {
                    "text": text,
                    "sentences": sentences,
                    "updated_at": updated_at,
                },
                indent=2,
                ensure_ascii=False,
            ),
        )
        with self.transcript_snapshots_path.open("a", encoding="utf-8") as handle:
            handle.write(
                json.dumps(
                    {
                        "updated_at": updated_at,
                        "text": text,
                        "sentences": sentences,
                    },
                    ensure_ascii=False,
                )
                + "\n"
            )

    def snapshot_text(self) -> str:
        with self.lock:
            return self.transcript_text

    def full_retranscribe_file(
        self,
        audio_path: Path,
        final_txt_path: Path,
        final_json_path: Path,
    ) -> str:
        if self.model is None:
            raise RuntimeError("Model is not loaded.")

        result = self.model.generate(
            str(audio_path),
            chunk_duration=30.0,
            overlap_duration=10.0,
        )
        text = result.text.strip()
        sentences = [
            {
                "text": sentence.text.strip(),
                "start": sentence.start,
                "end": sentence.end,
            }
            for sentence in result.sentences
        ]
        finished_at = datetime.now().isoformat()
        atomic_write_text(final_txt_path, text + "\n")
        atomic_write_text(
            final_json_path,
            json.dumps(
                {
                    "text": text,
                    "sentences": sentences,
                    "source_audio": str(audio_path),
                    "finished_at": finished_at,
                },
                indent=2,
                ensure_ascii=False,
            ),
        )
        return text


def run(args: argparse.Namespace) -> int:
    config = merge_cli_overrides(load_config(args.config), args)

    if args.list_devices:
        print_devices()
        return 0

    if args.rewrite_transcript is not None:
        return rewrite_existing_transcript(
            args.rewrite_transcript,
            model=config.ollama_model,
            timeout_seconds=config.ollama_timeout_seconds,
            minutes_output=args.minutes_output,
        )

    device, device_info = resolve_input_device(args.config, config)
    channels = config.channels or int(device_info["max_input_channels"])
    if channels <= 0:
        raise RuntimeError("Selected device has no input channels.")
    device_info["max_input_channels"] = channels

    session_name = datetime.now().strftime("%Y%m%d_%H%M%S")
    session_dir = Path(config.output_dir) / session_name
    session_dir.mkdir(parents=True, exist_ok=True)

    full_audio_path = session_dir / "meeting.wav"
    transcript_txt_path = session_dir / "transcript_live.txt"
    transcript_json_path = session_dir / "transcript_live.json"
    transcript_snapshots_path = session_dir / "transcript_snapshots.jsonl"
    final_txt_path = session_dir / "transcript_final.txt"
    final_json_path = session_dir / "transcript_final.json"
    minutes_txt_path = session_dir / "meeting_minutes.txt"
    minutes_json_path = session_dir / "meeting_minutes.json"

    recorder = Recorder(
        device=device,
        device_info=device_info,
        output_path=full_audio_path,
        input_gain=config.input_gain,
        auto_gain_target_peak=config.auto_gain_target_peak,
        max_auto_gain=config.max_auto_gain,
    )
    transcriber = RollingTranscriber(
        model_name=config.model,
        sample_rate=config.target_sample_rate,
        chunk_seconds=config.chunk_seconds,
        overlap_seconds=config.overlap_seconds,
        transcript_txt_path=transcript_txt_path,
        transcript_json_path=transcript_json_path,
        transcript_snapshots_path=transcript_snapshots_path,
    )

    should_stop = threading.Event()

    def request_stop(signum: int | None = None, frame: Any | None = None) -> None:
        should_stop.set()

    signal.signal(signal.SIGINT, request_stop)
    signal.signal(signal.SIGTERM, request_stop)

    CONSOLE.print(f"[green]Saving outputs in[/green] {session_dir}")
    CONSOLE.print(
        f"[green]Recording from[/green] {device_info['name']} "
        f"(sr={recorder.sample_rate}, channels={recorder.channels})"
    )
    CONSOLE.print(f"[green]Base input gain:[/green] {config.input_gain:.2f}x")
    if config.ollama_minutes_enabled:
        CONSOLE.print(f"[green]Meeting minutes model:[/green] {config.ollama_model}")
    CONSOLE.print("[green]Press Ctrl+C to stop the meeting recorder.[/green]")
    CONSOLE.print(f"[green]Live transcript:[/green] {transcript_txt_path}")

    recorder.start()
    transcriber.load()

    started_at = time.time()
    try:
        with Live(
            render_status("", session_dir, 0.0, 0, 0.0, 0.0, 0.0, 1.0),
            console=CONSOLE,
            refresh_per_second=2,
        ) as live:
            while not should_stop.is_set():
                time.sleep(0.4)
                audio = recorder.snapshot()
                transcriber.process_available_audio(audio, source_rate=recorder.sample_rate, final=False)
                transcript = transcriber.snapshot_text()
                input_rms, input_peak, silent_for_seconds = recorder.input_levels()
                applied_gain = recorder.current_gain()
                live.update(
                    render_status(
                        transcript,
                        session_dir,
                        time.time() - started_at,
                        len(transcript),
                        input_rms,
                        input_peak,
                        silent_for_seconds,
                        applied_gain,
                    )
                )
    finally:
        recorder.stop()

    audio = recorder.snapshot()
    transcriber.process_available_audio(audio, source_rate=recorder.sample_rate, final=True)
    live_text = transcriber.snapshot_text()
    if config.full_retranscribe_on_stop:
        CONSOLE.print("[green]Running final full-file retranscription...[/green]")
        final_text = transcriber.full_retranscribe_file(
            audio_path=full_audio_path,
            final_txt_path=final_txt_path,
            final_json_path=final_json_path,
        )
    else:
        final_text = live_text
        atomic_write_text(final_txt_path, final_text + "\n")
        atomic_write_text(
            final_json_path,
            json.dumps(
                {
                    "text": final_text,
                    "source_audio": str(full_audio_path),
                    "device": device_info["name"],
                    "sample_rate": recorder.sample_rate,
                    "channels": recorder.channels,
                    "chunk_seconds": config.chunk_seconds,
                    "overlap_seconds": config.overlap_seconds,
                    "finished_at": datetime.now().isoformat(),
                },
                indent=2,
                ensure_ascii=False,
            ),
        )

    CONSOLE.print(f"[green]Meeting audio:[/green] {full_audio_path}")
    CONSOLE.print(f"[green]Final transcript:[/green] {final_txt_path}")
    if config.ollama_minutes_enabled:
        try:
            minutes_text, minutes_chunk_count = generate_meeting_minutes(
                transcript_text=final_text,
                model=config.ollama_model,
                timeout_seconds=config.ollama_timeout_seconds,
            )
            write_minutes_outputs(
                transcript_path=final_txt_path,
                minutes_text=minutes_text,
                minutes_chunk_count=minutes_chunk_count,
                model=config.ollama_model,
                minutes_txt_path=minutes_txt_path,
                minutes_json_path=minutes_json_path,
                source_audio=full_audio_path,
            )
            CONSOLE.print(f"[green]Meeting minutes:[/green] {minutes_txt_path}")
        except Exception as exc:
            CONSOLE.print(
                f"[yellow]Skipping meeting minutes generation because Ollama failed:[/yellow] {exc}"
            )
    return 0


def main() -> int:
    args = parse_args()
    try:
        return run(args)
    except KeyboardInterrupt:
        return 130
    except Exception as exc:
        CONSOLE.print(f"[red]{type(exc).__name__}:[/red] {exc}")
        return 1


if __name__ == "__main__":
    sys.exit(main())
