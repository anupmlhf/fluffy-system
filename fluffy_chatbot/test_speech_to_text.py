import json
from array import array

import speech_to_text


class FakeQueue:
    def __init__(self) -> None:
        self.data = None

    def put(self, data: bytes) -> None:
        self.data = data

    def get(self) -> bytes:
        if self.data is None:
            raise KeyboardInterrupt
        data = self.data
        self.data = None
        return data


class FakeRecognizer:
    def AcceptWaveform(self, _data: bytes) -> bool:
        return False

    def PartialResult(self) -> str:
        return json.dumps({"partial": "hello"})

    def FinalResult(self) -> str:
        return json.dumps({"text": "hello world"})


class FakeInputStream:
    def __init__(self, callback, **_kwargs) -> None:
        self.callback = callback

    def __enter__(self):
        self.callback(b"\0\0", 1, None, None)
        return self

    def __exit__(self, *_args) -> None:
        return None


class SequenceQueue:
    def __init__(self) -> None:
        self.data = [
            array("h", [1000] * 4000).tobytes(),
            array("h", [0] * 4000).tobytes(),
            array("h", [0] * 4000).tobytes(),
            array("h", [0] * 4000).tobytes(),
        ]

    def put(self, _data: bytes) -> None:
        return None

    def get(self) -> bytes:
        if not self.data:
            raise AssertionError("transcription did not stop after 3 seconds of silence")
        return self.data.pop(0)


def test_live_transcription_displays_partial_and_final_text(monkeypatch, capsys):
    monkeypatch.setattr(speech_to_text.queue, "Queue", FakeQueue)
    monkeypatch.setattr(
        speech_to_text.sd,
        "query_devices",
        lambda *_args: {"default_samplerate": 16000, "name": "test microphone"},
    )
    monkeypatch.setattr(speech_to_text.sd, "RawInputStream", FakeInputStream)
    monkeypatch.setattr(speech_to_text, "Model", lambda **_kwargs: object())
    monkeypatch.setattr(speech_to_text, "KaldiRecognizer", lambda *_args: FakeRecognizer())
    monkeypatch.setattr("sys.argv", ["speech_to_text.py"])

    assert speech_to_text.main() == 0
    output = capsys.readouterr().out
    assert "Please speak" in output
    assert "hello" in output
    assert "hello world" in output
    assert "Stopped." in output
    assert "Mic peak:" not in output


def test_list_devices_exits_successfully(monkeypatch, capsys):
    monkeypatch.setattr(speech_to_text.sd, "query_devices", lambda: "microphone")
    monkeypatch.setattr("sys.argv", ["speech_to_text.py", "--list-devices"])

    assert speech_to_text.main() == 0
    assert capsys.readouterr().out.strip() == "microphone"


def test_transcribe_once_returns_recognized_utterance(monkeypatch, capsys):
    monkeypatch.setattr(speech_to_text.queue, "Queue", FakeQueue)
    monkeypatch.setattr(
        speech_to_text.sd,
        "query_devices",
        lambda *_args: {"default_samplerate": 16000, "name": "test microphone"},
    )
    monkeypatch.setattr(speech_to_text.sd, "RawInputStream", FakeInputStream)
    monkeypatch.setattr(speech_to_text, "KaldiRecognizer", lambda *_args: FakeRecognizer())

    clock_values = iter([0.0, 1.0, 2.0, 3.0])
    monkeypatch.setattr(speech_to_text.time, "monotonic", lambda: next(clock_values))
    monkeypatch.setattr(speech_to_text.queue, "Queue", SequenceQueue)

    transcript = speech_to_text.transcribe_once(object())

    assert transcript == "hello world"
    output = capsys.readouterr().out
    assert "Listening on test microphone" in output
    assert "\rYou: hello" in output
    assert "\rYou: hello world" in output


def test_transcribe_once_ctrl_c_finishes_current_prompt(monkeypatch):
    monkeypatch.setattr(speech_to_text.queue, "Queue", FakeQueue)
    monkeypatch.setattr(
        speech_to_text.sd,
        "query_devices",
        lambda *_args: {"default_samplerate": 16000, "name": "test microphone"},
    )
    monkeypatch.setattr(speech_to_text.sd, "RawInputStream", FakeInputStream)
    monkeypatch.setattr(speech_to_text, "KaldiRecognizer", lambda *_args: FakeRecognizer())

    assert speech_to_text.transcribe_once(object()) == "hello world"
