# C++ Speech to Text

This is the native C++ version of the local microphone transcription tool. It
uses the Vosk C API for recognition and PortAudio for microphone input.

## Dependencies

You need a Vosk API package built for your operating system and CPU architecture.
The directory passed as `VOSK_DIR` must contain `include/vosk_api.h` and
`lib/libvosk` (for example, `libvosk.dylib` on macOS or `libvosk.so` on Linux).
Use the [Vosk API releases](https://github.com/alphacep/vosk-api/releases) or
build the API from source for your platform.

Install PortAudio and `pkg-config`:

### macOS

```bash
brew install portaudio pkg-config
```

### Raspberry Pi OS

```bash
sudo apt update
sudo apt install build-essential pkg-config portaudio19-dev
```

Obtain a Vosk API library compatible with the Pi's OS and architecture before
building. The Raspberry Pi and macOS libraries are not interchangeable.

## Build

From this directory, set `VOSK_DIR` to the extracted Vosk API package:

```bash
make VOSK_DIR=/path/to/vosk-api
```

If PortAudio's pkg-config package has a different name on your system, override
`PORTAUDIO_PACKAGE` when building.

## Model and run

Download and extract an English model from the
[Vosk model list](https://alphacephei.com/vosk/models). A small model is suitable
for Raspberry Pi devices. Then pass the extracted model directory:

```bash
./speech_to_text --model /path/to/vosk-model
```

By default, the program looks for a model directory named `model` beside the
executable. Use `--list-devices` to view microphone input devices and
`--device ID` to select one:

```bash
./speech_to_text --list-devices
./speech_to_text --model /path/to/vosk-model --device 2
```

Press Ctrl+C to stop. Recognition runs locally; model files are not included in
this source tree. Run `make clean` to remove the compiled executable.
