"""Transcribe live microphone audio with a local Vosk model."""

import argparse
import json
import queue
import sys

import sounddevice as sd
from vosk import KaldiRecognizer, Model

BLOCK_SIZE = 8000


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
