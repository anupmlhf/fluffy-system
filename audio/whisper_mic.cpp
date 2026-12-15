// Real-time speech recognition from microphone using whisper.cpp + miniaudio
//
// Capture audio from the default microphone and transcribe it in real-time
// using a sliding-window approach with whisper_full().
//
// Build (standalone, from whisper.cpp/ directory):
//   g++ -std=c++17 -O2 -Wall -Wextra \
//       examples/whisper_mic.cpp \
//       -I. -Iexamples -Iggml/include \
//       -Lbuild/bin -lwhisper -lggml -lggml-cpu -lggml-metal \
//       -framework Accelerate -framework CoreFoundation -framework CoreAudio \
//       -framework AudioUnit -lm -lpthread -ldl \
//       -o build/bin/whisper_mic
//
// Run (from whisper.cpp/ directory):
//   ./build/bin/whisper_mic -m models/ggml-base.en.bin
//
// Options:
//   -m FNAME    model path              (default: models/ggml-base.en.bin)
//   -t N        number of threads       (default: 4)
//   --step N    processing step ms      (default: 3000)
//   --length N  context window length ms (default: 10000)
//   --keep N    overlap between steps ms (default: 200)
//   -l LANG     spoken language         (default: en)
//   -ng         disable GPU
//   -nfa        disable flash attention
//   -ps         print special tokens
//   -nt         no timestamps
//   -tr         translate to English
//   -h          show this help

#define MINIAUDIO_IMPLEMENTATION
#include "miniaudio.h"
#include "whisper.h"

#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <iostream>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

static constexpr int SAMPLE_RATE = WHISPER_SAMPLE_RATE; // 16000 Hz
static constexpr int CHANNELS = 1;

// Simple circular ring buffer for passing audio from the capture callback
// to the main processing thread.
class AudioRingBuffer {
public:
    explicit AudioRingBuffer(size_t capacity) : buffer_(capacity) {}

    // Called by miniaudio capture callback (audio thread)
    void write(const float* data, size_t n) {
        std::lock_guard<std::mutex> lock(mutex_);
        for (size_t i = 0; i < n; ++i) {
            buffer_[write_pos_] = data[i];
            write_pos_ = (write_pos_ + 1) % buffer_.size();
            if (count_ < buffer_.size()) {
                count_++;
            } else {
                read_pos_ = (read_pos_ + 1) % buffer_.size();
            }
        }
    }

    // Called by main thread
    size_t read(float* data, size_t n) {
        std::lock_guard<std::mutex> lock(mutex_);
        size_t to_read = std::min(n, count_);
        for (size_t i = 0; i < to_read; ++i) {
            data[i] = buffer_[read_pos_];
            read_pos_ = (read_pos_ + 1) % buffer_.size();
        }
        count_ -= to_read;
        return to_read;
    }

    size_t available() const {
        std::lock_guard<std::mutex> lock(mutex_);
        return count_;
    }

    void clear() {
        std::lock_guard<std::mutex> lock(mutex_);
        write_pos_ = 0;
        read_pos_ = 0;
        count_ = 0;
    }

private:
    std::vector<float> buffer_;
    size_t write_pos_ = 0;
    size_t read_pos_ = 0;
    size_t count_ = 0;
    mutable std::mutex mutex_;
};

// miniaudio capture callback — runs on the audio thread
static void capture_callback(ma_device* pDevice, void* pOutput,
                              const void* pInput, ma_uint32 frameCount) {
    auto* ring = static_cast<AudioRingBuffer*>(pDevice->pUserData);
    if (pInput) {
        ring->write(static_cast<const float*>(pInput),
                    frameCount * pDevice->capture.channels);
    }
    (void)pOutput;
}

// Timestamp helper: centiseconds -> "MM:SS.mmm"
static std::string to_timestamp(int64_t t, bool /*comma*/) {
    int64_t ms = t * 10; // whisper times are in centiseconds (10 ms units)
    int64_t h = ms / 3600000;
    ms %= 3600000;
    int64_t m = ms / 60000;
    ms %= 60000;
    int64_t s = ms / 1000;
    ms %= 1000;
    char buf[32];
    std::snprintf(buf, sizeof(buf), "%02lld:%02lld:%02lld.%03lld",
                  (long long)h, (long long)m, (long long)s, (long long)ms);
    return std::string(buf);
}

// -----------------------------------------------------------------------------
int main(int argc, char** argv) {
    // ---- parse command-line options ---------------------------------------
    std::string model_path = "models/ggml-base.en.bin";
    int32_t n_threads = 4;
    int32_t step_ms = 3000;
    int32_t length_ms = 10000;
    int32_t keep_ms = 200;
    bool print_special = false;
    bool no_timestamps = false;
    bool translate = false;
    std::string language = "en";
    bool use_gpu = true;
    bool flash_attn = true;

    for (int i = 1; i < argc; ++i) {
        std::string arg = argv[i];
        if (arg == "-h" || arg == "--help") {
            printf("\nusage: %s [options]\n", argv[0]);
            printf("\noptions:\n");
            printf("  -m FNAME    model path              (default: %s)\n", model_path.c_str());
            printf("  -t N        number of threads       (default: %d)\n", n_threads);
            printf("  --step N    processing step ms      (default: %d)\n", step_ms);
            printf("  --length N  context window length ms (default: %d)\n", length_ms);
            printf("  --keep N    overlap between steps ms (default: %d)\n", keep_ms);
            printf("  -l LANG     spoken language         (default: %s)\n", language.c_str());
            printf("  -ng         disable GPU\n");
            printf("  -nfa        disable flash attention\n");
            printf("  -ps         print special tokens\n");
            printf("  -nt         no timestamps\n");
            printf("  -tr         translate to English\n");
            printf("  -h          show this help\n");
            printf("\n");
            return 0;
        } else if (arg == "-m" && i + 1 < argc) {
            model_path = argv[++i];
        } else if (arg == "-t" && i + 1 < argc) {
            n_threads = std::stoi(argv[++i]);
        } else if (arg == "--step" && i + 1 < argc) {
            step_ms = std::stoi(argv[++i]);
        } else if (arg == "--length" && i + 1 < argc) {
            length_ms = std::stoi(argv[++i]);
        } else if (arg == "--keep" && i + 1 < argc) {
            keep_ms = std::stoi(argv[++i]);
        } else if (arg == "-l" && i + 1 < argc) {
            language = argv[++i];
        } else if (arg == "-ng") {
            use_gpu = false;
        } else if (arg == "-nfa") {
            flash_attn = false;
        } else if (arg == "-ps") {
            print_special = true;
        } else if (arg == "-nt") {
            no_timestamps = true;
        } else if (arg == "-tr") {
            translate = true;
        } else {
            fprintf(stderr, "error: unknown argument: %s\n", arg.c_str());
            return 1;
        }
    }

    // ---- derived parameters -----------------------------------------------
    const int n_samples_step = (int)(1e-3 * step_ms * SAMPLE_RATE);
    const int n_samples_len  = (int)(1e-3 * length_ms * SAMPLE_RATE);
    const int n_samples_keep = (int)(1e-3 * keep_ms * SAMPLE_RATE);

    // ---- initialize ring buffer -------------------------------------------
    size_t ring_capacity =
        (size_t)(((length_ms + step_ms) * SAMPLE_RATE) / 1000) + 1024;
    AudioRingBuffer ring(ring_capacity);

    // ---- initialize miniaudio capture device ------------------------------
    ma_device_config deviceConfig = ma_device_config_init(ma_device_type_capture);
    deviceConfig.capture.pDeviceID = nullptr; // default capture device
    deviceConfig.capture.format = ma_format_f32;
    deviceConfig.capture.channels = CHANNELS;
    deviceConfig.sampleRate = SAMPLE_RATE;
    deviceConfig.dataCallback = capture_callback;
    deviceConfig.pUserData = &ring;

    ma_device device;
    if (ma_device_init(nullptr, &deviceConfig, &device) != MA_SUCCESS) {
        fprintf(stderr, "Failed to initialize capture device\n");
        return 1;
    }

    if (ma_device_start(&device) != MA_SUCCESS) {
        fprintf(stderr, "Failed to start capture device\n");
        ma_device_uninit(&device);
        return 1;
    }

    fprintf(stderr, "Microphone capture started. Speak now...\n");

    // ---- initialize whisper -----------------------------------------------
    struct whisper_context_params cparams = whisper_context_default_params();
    cparams.use_gpu = use_gpu;
    cparams.flash_attn = flash_attn;

    struct whisper_context* ctx =
        whisper_init_from_file_with_params(model_path.c_str(), cparams);
    if (ctx == nullptr) {
        fprintf(stderr, "Failed to initialize whisper context from %s\n",
                model_path.c_str());
        ma_device_uninit(&device);
        return 1;
    }

    // ---- processing buffers -----------------------------------------------
    std::vector<float> pcmf32(n_samples_len, 0.0f);
    std::vector<float> pcmf32_old;
    std::vector<float> pcmf32_new;

    bool is_running = true;

    printf("[Start speaking. Press Ctrl+C to stop]\n");
    fflush(stdout);

    // ---- main loop --------------------------------------------------------
    while (is_running) {
        // Wait until we have at least step_ms of audio in the ring buffer
        while (true) {
            size_t avail = ring.available();
            if (avail >= (size_t)n_samples_step) {
                break;
            }
            std::this_thread::sleep_for(std::chrono::milliseconds(10));
        }

        // Read step_ms of audio from the ring buffer
        pcmf32_new.assign(n_samples_step, 0.0f);
        size_t n_read = ring.read(pcmf32_new.data(), n_samples_step);
        if (n_read < (size_t)n_samples_step) {
            continue;
        }

        // Build the full context: keep some old audio + new audio
        int n_samples_take = std::min(
            (int)pcmf32_old.size(),
            std::max(0, n_samples_keep + n_samples_len - (int)n_read));

        int n_samples_total = n_samples_take + (int)n_read;
        pcmf32.resize(n_samples_total);

        for (int i = 0; i < n_samples_take; ++i) {
            pcmf32[i] = pcmf32_old[pcmf32_old.size() - n_samples_take + i];
        }
        std::memcpy(pcmf32.data() + n_samples_take, pcmf32_new.data(),
                    n_read * sizeof(float));

        pcmf32_old = pcmf32; // save full buffer for next iteration's overlap

        // ---- run whisper inference ----------------------------------------
        {
            whisper_full_params wparams =
                whisper_full_default_params(WHISPER_SAMPLING_GREEDY);
            wparams.print_progress = false;
            wparams.print_special = print_special;
            wparams.print_realtime = false;
            wparams.print_timestamps = !no_timestamps;
            wparams.translate = translate;
            wparams.single_segment = true;
            wparams.max_tokens = 32;
            wparams.language = language.c_str();
            wparams.n_threads = n_threads;

            if (whisper_full(ctx, wparams, pcmf32.data(),
                             (int)pcmf32.size()) != 0) {
                fprintf(stderr, "Failed to process audio\n");
                break;
            }

            // Print transcription result
            printf("\33[2K\r"); // clear current line
            printf("%s", std::string(100, ' ').c_str()); // overwrite previous
            printf("\33[2K\r");

            const int n_segments = whisper_full_n_segments(ctx);
            for (int i = 0; i < n_segments; ++i) {
                const char* text = whisper_full_get_segment_text(ctx, i);
                if (no_timestamps) {
                    printf("%s", text);
                    fflush(stdout);
                } else {
                    int64_t t0 = whisper_full_get_segment_t0(ctx, i);
                    int64_t t1 = whisper_full_get_segment_t1(ctx, i);
                    std::string output =
                        "[" + to_timestamp(t0, false) + " --> " +
                        to_timestamp(t1, false) + "]  " + text + "\n";
                    printf("%s", output.c_str());
                    fflush(stdout);
                }
            }
        }

        // Keep overlap for next iteration to mitigate word-boundary issues
        if (n_samples_keep > 0 && (int)pcmf32.size() > n_samples_keep) {
            pcmf32_old.assign(pcmf32.end() - n_samples_keep, pcmf32.end());
        } else {
            pcmf32_old.clear();
        }

        fflush(stdout);
    }

    // ---- cleanup ----------------------------------------------------------
    ma_device_uninit(&device);
    whisper_print_timings(ctx);
    whisper_free(ctx);

    return 0;
}