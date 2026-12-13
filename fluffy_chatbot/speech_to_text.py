"""Transcribe live microphone audio with a local Vosk model."""

import argparse
from array import array
import json
import queue
import sys
import time

import sounddevice as sd
from vosk import KaldiRecognizer, Model

BLOCK_SIZE = 8000
SILENCE_SECONDS = 3.0
SILENCE_RMS_THRESHOLD = 500


def _is_silent(data: bytes) -> bool:
    samples = array("h")
    samples.frombytes(data)
    if not samples:
        return True
    squared_sum = sum(sample * sample for sample in samples)
    return squared_sum <= SILENCE_RMS_THRESHOLD**2 * len(samples)


def transcribe_once(model: Model, device: int | None = None) -> str:
    """Stream a spoken utterance until 3 seconds of silence or Ctrl+C."""
    audio_queue: queue.Queue[bytes] = queue.Queue()
    device_info = sd.query_devices(device, "input")
    sample_rate = int(device_info["default_samplerate"])
    recognizer = KaldiRecognizer(model, sample_rate)
    completed_text = []
    last_speech_at = None
    last_displayed_text = ""

    def on_audio(indata, _frames, _time_info, status) -> None:
        if status:
            print(f"Audio input warning: {status}", file=sys.stderr)
        audio_queue.put(bytes(indata))

    def finish() -> str:
        final_text = json.loads(recognizer.FinalResult()).get("text", "").strip()
        if final_text:
            completed_text.append(final_text)
        text = " ".join(completed_text).strip()
        print(f"\rYou: {text}", flush=True)
        return text

    print(
        f"Listening on {device_info['name']}. Speak; "
        "3 seconds of silence or Ctrl+C finishes the prompt."
    )
    print("You: ", end="", flush=True)
    try:
        with sd.RawInputStream(
            samplerate=sample_rate,
            blocksize=BLOCK_SIZE,
            device=device,
            dtype="int16",
            channels=1,
            callback=on_audio,
        ):
            while True:
                data = audio_queue.get()
                now = time.monotonic()
                silent = _is_silent(data)
                if not silent:
                    last_speech_at = now

                if recognizer.AcceptWaveform(data):
                    text = json.loads(recognizer.Result()).get("text", "").strip()
                    if text:
                        completed_text.append(text)

                partial_text = json.loads(recognizer.PartialResult()).get("partial", "").strip()
                displayed_text = " ".join([*completed_text, partial_text]).strip()
                if displayed_text != last_displayed_text:
                    print(f"\rYou: {displayed_text}", end="", flush=True)
                    last_displayed_text = displayed_text

                if (
                    silent
                    and last_speech_at is not None
                    and now - last_speech_at >= SILENCE_SECONDS
                ):
                    return finish()
    except KeyboardInterrupt:
        return finish()


def main() -> int:
    parser = argparse.ArgumentParser(description="Transcribe live microphone audio locally.")
    parser.add_argument("--device", type=int, help="Input device ID; uses the default microphone if omitted")
    parser.add_argument("--list-devices", action="store_true", help="List audio input devices and exit")
    args = parser.parse_args()

    if args.list_devices:
        print(sd.query_devices())
        return 0

    audio_queue: queue.Queue[bytes] = queue.Queue()
    device_info = sd.query_devices(args.device, "input")
    sample_rate = int(device_info["default_samplerate"])
    model = Model(lang="en-us")
    recognizer = KaldiRecognizer(model, sample_rate)

    def on_audio(indata, _frames, _time_info, status) -> None:
        if status:
            print(f"Audio input warning: {status}", file=sys.stderr)
        audio_queue.put(bytes(indata))

    print(f"Listening on {device_info['name']}. Please speak. Press Ctrl+C to stop.")
    try:
        with sd.RawInputStream(
            samplerate=sample_rate,
            blocksize=BLOCK_SIZE,
            device=args.device,
            dtype="int16",
            channels=1,
            callback=on_audio,
        ):
            while True:
                data = audio_queue.get()
                if recognizer.AcceptWaveform(data):
                    text = json.loads(recognizer.Result()).get("text", "").strip()
                    if text:
                        print(f"\r\033[K{text}", flush=True)
                else:
                    partial = json.loads(recognizer.PartialResult()).get("partial", "").strip()
                    if partial:
                        print(f"\r\033[K{partial}", end="", flush=True)
    except KeyboardInterrupt:
        print()
        final_text = json.loads(recognizer.FinalResult()).get("text", "").strip()
        if final_text:
            print(final_text)
        print("Stopped.")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
