#include <array>
#include <csignal>
#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <iostream>
#include <memory>
#include <stdexcept>
#include <string>

#include <portaudio.h>
#include <vosk_api.h>

namespace {

constexpr unsigned long kFramesPerBuffer = 8000;
volatile std::sig_atomic_t g_running = 1;

void handle_sigint(int) {
    g_running = 0;
}

void check_portaudio(PaError error, const std::string& action) {
    if (error != paNoError) {
        throw std::runtime_error(action + ": " + Pa_GetErrorText(error));
    }
}

class PortAudioSession {
public:
    PortAudioSession() {
        check_portaudio(Pa_Initialize(), "Could not initialize PortAudio");
    }

    ~PortAudioSession() {
        Pa_Terminate();
    }

    PortAudioSession(const PortAudioSession&) = delete;
    PortAudioSession& operator=(const PortAudioSession&) = delete;
};

struct StreamCloser {
    void operator()(PaStream* stream) const {
        if (stream != nullptr) {
            Pa_CloseStream(stream);
        }
    }
};

struct ModelDeleter {
    void operator()(VoskModel* model) const {
        if (model != nullptr) {
            vosk_model_free(model);
        }
    }
};

struct RecognizerDeleter {
    void operator()(VoskRecognizer* recognizer) const {
        if (recognizer != nullptr) {
            vosk_recognizer_free(recognizer);
        }
    }
};

using StreamPtr = std::unique_ptr<PaStream, StreamCloser>;
using ModelPtr = std::unique_ptr<VoskModel, ModelDeleter>;
using RecognizerPtr = std::unique_ptr<VoskRecognizer, RecognizerDeleter>;

std::string json_string_field(const std::string& json, const std::string& field) {
    const std::string key = "\"" + field + "\"";
    const auto key_position = json.find(key);
    if (key_position == std::string::npos) {
        return {};
    }

    const auto colon = json.find(':', key_position + key.size());
    if (colon == std::string::npos) {
        return {};
    }
    const auto opening_quote = json.find('"', colon + 1);
    if (opening_quote == std::string::npos) {
        return {};
    }

    std::string value;
    bool escaped = false;
    for (auto position = opening_quote + 1; position < json.size(); ++position) {
        const char character = json[position];
        if (escaped) {
            switch (character) {
                case '"':
                case '\\':
                case '/':
                    value += character;
                    break;
                case 'b':
                    value += '\b';
                    break;
                case 'f':
                    value += '\f';
                    break;
                case 'n':
                    value += '\n';
                    break;
                case 'r':
                    value += '\r';
                    break;
                case 't':
                    value += '\t';
                    break;
                default:
                    value += character;
                    break;
            }
            escaped = false;
        } else if (character == '\\') {
            escaped = true;
        } else if (character == '"') {
            return value;
        } else {
            value += character;
        }
    }
    return {};
}

void print_device_list() {
    const PaDeviceIndex device_count = Pa_GetDeviceCount();
    check_portaudio(device_count < 0 ? static_cast<PaError>(device_count) : paNoError,
                    "Could not enumerate audio devices");

    std::cout << "Input devices:\n";
    for (PaDeviceIndex index = 0; index < device_count; ++index) {
        const PaDeviceInfo* info = Pa_GetDeviceInfo(index);
        if (info != nullptr && info->maxInputChannels > 0) {
            std::cout << "  " << index << ": " << info->name << '\n';
        }
    }
}

int parse_device_id(const std::string& value) {
    std::size_t parsed_characters = 0;
    const int device_id = std::stoi(value, &parsed_characters);
    if (parsed_characters != value.size() || device_id < 0) {
        throw std::invalid_argument("Device ID must be a non-negative integer.");
    }
    return device_id;
}

int run(int argc, char* argv[]) {
    std::string model_path = "model";
    int requested_device = -1;
    bool list_devices = false;

    for (int index = 1; index < argc; ++index) {
        const std::string argument = argv[index];
        if (argument == "--help" || argument == "-h") {
            std::cout << "Usage: " << argv[0]
                      << " [--model PATH] [--device ID] [--list-devices]\n";
            return 0;
        }
        if (argument == "--list-devices") {
            list_devices = true;
            continue;
        }
        if (argument == "--model" || argument == "--device") {
            if (index + 1 >= argc) {
                throw std::invalid_argument(argument + " requires a value.");
            }
            const std::string value = argv[++index];
            if (argument == "--model") {
                model_path = value;
            } else {
                requested_device = parse_device_id(value);
            }
            continue;
        }
        throw std::invalid_argument("Unknown argument: " + argument);
    }

    PortAudioSession portaudio;
    if (list_devices) {
        print_device_list();
        return 0;
    }

    if (!std::filesystem::is_directory(model_path)) {
        throw std::runtime_error("Vosk model directory not found: " + model_path
                                 + " (pass its path with --model PATH)");
    }

    const PaDeviceIndex device_id =
        requested_device >= 0 ? static_cast<PaDeviceIndex>(requested_device)
                              : Pa_GetDefaultInputDevice();
    if (device_id == paNoDevice) {
        throw std::runtime_error("No default microphone found. Use --list-devices.");
    }

    const PaDeviceInfo* device_info = Pa_GetDeviceInfo(device_id);
    if (device_info == nullptr || device_info->maxInputChannels < 1) {
        throw std::runtime_error("Selected device is not a valid audio input device.");
    }

    ModelPtr model(vosk_model_new(model_path.c_str()));
    if (!model) {
        throw std::runtime_error("Could not load Vosk model from: " + model_path);
    }

    const auto sample_rate = static_cast<int>(device_info->defaultSampleRate);
    RecognizerPtr recognizer(vosk_recognizer_new(model.get(), sample_rate));
    if (!recognizer) {
        throw std::runtime_error("Could not create Vosk recognizer.");
    }

    PaStreamParameters input_parameters{};
    input_parameters.device = device_id;
    input_parameters.channelCount = 1;
    input_parameters.sampleFormat = paInt16;
    input_parameters.suggestedLatency = device_info->defaultLowInputLatency;
    input_parameters.hostApiSpecificStreamInfo = nullptr;

    PaStream* raw_stream = nullptr;
    check_portaudio(
        Pa_OpenStream(&raw_stream, &input_parameters, nullptr, sample_rate,
                      kFramesPerBuffer, paClipOff, nullptr, nullptr),
        "Could not open microphone");
    StreamPtr stream(raw_stream);
    check_portaudio(Pa_StartStream(stream.get()), "Could not start microphone");

    std::signal(SIGINT, handle_sigint);
    std::array<std::int16_t, kFramesPerBuffer> audio{};
    const auto audio_bytes = static_cast<int>(audio.size() * sizeof(audio[0]));

    std::cout << "Listening on " << device_info->name
              << ". Please speak. Press Ctrl+C to stop.\n";
    while (g_running != 0) {
        const PaError read_error =
            Pa_ReadStream(stream.get(), audio.data(), kFramesPerBuffer);
        if (read_error == paInputOverflowed) {
            std::cerr << "Audio input warning: input overflowed.\n";
        } else {
            check_portaudio(read_error, "Could not read microphone audio");
        }

        const char* audio_data = reinterpret_cast<const char*>(audio.data());
        if (vosk_recognizer_accept_waveform(recognizer.get(), audio_data, audio_bytes)) {
            const std::string result = vosk_recognizer_result(recognizer.get());
            const std::string text = json_string_field(result, "text");
            if (!text.empty()) {
                std::cout << "\r\033[K" << text << '\n' << std::flush;
            }
        } else {
            const std::string partial =
                json_string_field(vosk_recognizer_partial_result(recognizer.get()), "partial");
            if (!partial.empty()) {
                std::cout << "\r\033[K" << partial << std::flush;
            }
        }
    }

    check_portaudio(Pa_StopStream(stream.get()), "Could not stop microphone");
    std::cout << '\n';
    const std::string final_result = vosk_recognizer_final_result(recognizer.get());
    const std::string final_text = json_string_field(final_result, "text");
    if (!final_text.empty()) {
        std::cout << final_text << '\n';
    }
    std::cout << "Stopped.\n";
    return 0;
}

}  // namespace

int main(int argc, char* argv[]) {
    try {
        return run(argc, argv);
    } catch (const std::exception& error) {
        std::cerr << "Error: " << error.what() << '\n';
        return EXIT_FAILURE;
    }
}
