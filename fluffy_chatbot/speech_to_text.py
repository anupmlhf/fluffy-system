"""Transcribe live microphone audio with a local MLX Whisper model."""

import argparse
from array import array
import os
import queue
import sys
import time
from pathlib import Path

import sounddevice as sd

SAMPLE_RATE = 16000
BLOCK_SIZE = 8000
SILENCE_SECONDS = 3.0
SILENCE_RMS_THRESHOLD = 500 / 32768
PARTIAL_TRANSCRIPTION_INTERVAL = 2.0
DEFAULT_MODEL_REPO = "mlx-community/whisper-base.en-mlx"


def _default_model_cache() -> Path:
    if hub_cache := os.environ.get("HF_HUB_CACHE"):
        cache_root = Path(hub_cache).expanduser()
    elif hf_home := os.environ.get("HF_HOME"):
        cache_root = Path(hf_home).expanduser() / "hub"
    else:
        cache_root = (
            Path(os.environ.get("XDG_CACHE_HOME", Path.home() / ".cache")).expanduser()
            / "huggingface"
            / "hub"
        )
    cache_name = f"models--{DEFAULT_MODEL_REPO.replace('/', '--')}"
    return cache_root / cache_name


DEFAULT_MODEL_CACHE = _default_model_cache()
DEFAULT_MODEL = str(DEFAULT_MODEL_CACHE)


def resolve_model_path(model: str) -> str:
    """Resolve a local MLX model directory without fetching model files."""
    model_path = Path(model).expanduser()
    if model_path == DEFAULT_MODEL_CACHE:
        snapshots_dir = model_path / "snapshots"
        revisions = []
        main_ref = model_path / "refs" / "main"
        if main_ref.is_file():
            revisions.append(snapshots_dir / main_ref.read_text().strip())
        if snapshots_dir.is_dir():
            revisions.extend(
                sorted(
                    snapshots_dir.iterdir(),
                    key=lambda path: path.stat().st_mtime,
                    reverse=True,
                )
            )
        for snapshot in dict.fromkeys(revisions):
            if (
                (snapshot / "config.json").is_file()
                and (snapshot / "weights.npz").is_file()
            ):
                return str(snapshot.resolve())
    elif (
        (model_path / "config.json").is_file()
        and (model_path / "weights.npz").is_file()
    ):
        return str(model_path.resolve())

    raise FileNotFoundError(
        f"No local MLX Whisper model found at {model_path}. "
        "Pass a local model directory with --model or set WHISPER_MODEL. "
        "Model IDs are not downloaded automatically."
    )


def _is_silent(data: bytes) -> bool:
    samples = array("f")
    samples.frombytes(data)
    if not samples:
        return True
    squared_sum = sum(sample * sample for sample in samples)
    return squared_sum <= SILENCE_RMS_THRESHOLD**2 * len(samples)


def _transcribe_audio(audio_data: bytes, model: str) -> str:
    model_path = resolve_model_path(model)
    try:
        import mlx_whisper
        import numpy as np
    except ImportError as exc:
        raise RuntimeError(
            "Offline Whisper input requires mlx-whisper on Apple Silicon macOS."
        ) from exc

    audio = np.frombuffer(audio_data, dtype=np.float32)
    result = mlx_whisper.transcribe(
        audio,
        path_or_hf_repo=model_path,
        verbose=None,
    )
    return result.get("text", "").strip()


def transcribe_once(model: str, device: int | None = None) -> str:
    """Stream a spoken utterance until 3 seconds of silence or Ctrl+C."""
    model = resolve_model_path(model)
    audio_queue: queue.Queue[bytes] = queue.Queue()
    device_info = sd.query_devices(device, "input")
    audio_data = bytearray()
    last_speech_at = None
    last_transcription_at = None
    last_displayed_text = ""

    def on_audio(indata, _frames, _time_info, status) -> None:
        if status:
            print(f"Audio input warning: {status}", file=sys.stderr)
        audio_queue.put(bytes(indata))

    def display_transcript(text: str) -> None:
        nonlocal last_displayed_text
        if text.startswith(last_displayed_text):
            update = text[len(last_displayed_text):]
            if update:
                print(update, end="", flush=True)
        else:
            print(f"\r\033[KYou: {text}", end="", flush=True)
        last_displayed_text = text

    def finish() -> str:
        final_text = _transcribe_audio(bytes(audio_data), model) if audio_data else ""
        if final_text != last_displayed_text:
            display_transcript(final_text)
        print()
        return final_text

    print(
        f"Listening on {device_info['name']}. Speak; "
        "3 seconds of silence or Ctrl+C finishes the prompt."
    )
    print("You: ", end="", flush=True)
    try:
        with sd.RawInputStream(
            samplerate=SAMPLE_RATE,
            blocksize=BLOCK_SIZE,
            device=device,
            dtype="float32",
            channels=1,
            callback=on_audio,
        ):
            while True:
                data = audio_queue.get()
                now = time.monotonic()
                audio_data.extend(data)
                silent = _is_silent(data)
                if not silent:
                    last_speech_at = now
                    if last_transcription_at is None:
                        last_transcription_at = now

                if (
                    not silent
                    and last_transcription_at is not None
                    and now - last_transcription_at >= PARTIAL_TRANSCRIPTION_INTERVAL
                ):
                    partial_text = _transcribe_audio(bytes(audio_data), model)
                    if partial_text != last_displayed_text:
                        display_transcript(partial_text)
                    last_transcription_at = now

                if (
                    silent
                    and last_speech_at is not None
                    and now - last_speech_at >= SILENCE_SECONDS
                ):
                    return finish()
    except KeyboardInterrupt:
        return finish()


def main() -> int:
    parser = argparse.ArgumentParser(description="Transcribe microphone audio locally.")
    parser.add_argument("--device", type=int, help="Input device ID; uses the default microphone if omitted")
    parser.add_argument(
        "--model",
        default=os.environ.get("WHISPER_MODEL", DEFAULT_MODEL),
        help="Local MLX Whisper model directory; model files are never downloaded",
    )
    parser.add_argument("--list-devices", action="store_true", help="List audio input devices and exit")
    args = parser.parse_args()

    if args.list_devices:
        print(sd.query_devices())
        return 0

    try:
        transcribe_once(args.model, args.device)
    except KeyboardInterrupt:
        print()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
