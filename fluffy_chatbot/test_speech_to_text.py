from array import array

import pytest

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


class FakeInputStream:
    def __init__(self, callback, **_kwargs) -> None:
        self.callback = callback

    def __enter__(self):
        self.callback(array("f", [0.1] * 4000).tobytes(), 4000, None, None)
        return self

    def __exit__(self, *_args) -> None:
        return None


class SequenceQueue:
    def __init__(self) -> None:
        self.data = [
            array("f", [0.1] * 4000).tobytes(),
            array("f", [0.1] * 4000).tobytes(),
            array("f", [0.1] * 4000).tobytes(),
            array("f", [0.0] * 4000).tobytes(),
            array("f", [0.0] * 4000).tobytes(),
        ]

    def put(self, _data: bytes) -> None:
        return None

    def get(self) -> bytes:
        if not self.data:
            raise AssertionError("transcription did not stop after 3 seconds of silence")
        return self.data.pop(0)


def test_list_devices_exits_successfully(monkeypatch, capsys):
    monkeypatch.setattr(speech_to_text.sd, "query_devices", lambda: "microphone")
    monkeypatch.setattr("sys.argv", ["speech_to_text.py", "--list-devices"])

    assert speech_to_text.main() == 0
    assert capsys.readouterr().out.strip() == "microphone"


def test_default_model_resolves_to_cached_local_snapshot(tmp_path, monkeypatch):
    model_cache = tmp_path / "models--mlx-community--whisper-tiny"
    revision = "local-revision"
    snapshot = model_cache / "snapshots" / revision
    snapshot.mkdir(parents=True)
    (snapshot / "config.json").touch()
    (snapshot / "weights.npz").touch()
    refs = model_cache / "refs"
    refs.mkdir()
    (refs / "main").write_text(revision)
    monkeypatch.setattr(speech_to_text, "DEFAULT_MODEL_CACHE", model_cache)

    assert speech_to_text.resolve_model_path(str(model_cache)) == str(snapshot.resolve())


def test_model_id_is_rejected_without_downloading():
    with pytest.raises(
        FileNotFoundError,
        match="Model IDs are not downloaded automatically",
    ):
        speech_to_text.resolve_model_path("mlx-community/whisper-tiny")


def test_transcribe_once_streams_partial_and_final_text(monkeypatch, capsys):
    monkeypatch.setattr(speech_to_text.queue, "Queue", FakeQueue)
    monkeypatch.setattr(
        speech_to_text.sd,
        "query_devices",
        lambda *_args: {"default_samplerate": 44100, "name": "test microphone"},
    )
    monkeypatch.setattr(speech_to_text.sd, "RawInputStream", FakeInputStream)
    monkeypatch.setattr(speech_to_text, "resolve_model_path", lambda model: model)
    monkeypatch.setattr(
        speech_to_text,
        "_transcribe_audio",
        lambda audio, _model: (
            "hello"
            if len(audio) == 32000
            else "hello world"
            if len(audio) == 48000
            else "hello world again"
        ),
    )

    clock_values = iter([0.0, 2.0, 3.0, 4.0, 5.0])
    monkeypatch.setattr(speech_to_text.time, "monotonic", lambda: next(clock_values))
    monkeypatch.setattr(speech_to_text.queue, "Queue", SequenceQueue)
    monkeypatch.setattr(speech_to_text, "PARTIAL_TRANSCRIPTION_INTERVAL", 1.0)
    monkeypatch.setattr(speech_to_text, "SILENCE_SECONDS", 2.0)

    transcript = speech_to_text.transcribe_once("/models/whisper")

    assert transcript == "hello world again"
    output = capsys.readouterr().out
    assert "Listening on test microphone" in output
    assert "You: hello world again\n" in output
    assert output.count("hello") == 1


def test_ctrl_c_finishes_current_prompt(monkeypatch):
    monkeypatch.setattr(speech_to_text.queue, "Queue", FakeQueue)
    monkeypatch.setattr(
        speech_to_text.sd,
        "query_devices",
        lambda *_args: {"default_samplerate": 44100, "name": "test microphone"},
    )
    monkeypatch.setattr(speech_to_text.sd, "RawInputStream", FakeInputStream)
    monkeypatch.setattr(speech_to_text, "resolve_model_path", lambda model: model)
    monkeypatch.setattr(
        speech_to_text,
        "_transcribe_audio",
        lambda audio, model: "hello world" if audio and model == "/models/whisper" else "",
    )

    assert speech_to_text.transcribe_once("/models/whisper") == "hello world"


def test_is_silent_uses_float_audio_samples():
    assert speech_to_text._is_silent(array("f", [0.0, 0.001]).tobytes())
    assert not speech_to_text._is_silent(array("f", [0.1, 0.2]).tobytes())
