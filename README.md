# Fluffy Chatbot

Fluffy Chatbot is a terminal-based AI assistant built with LangGraph and LangChain. It combines live web search, local document retrieval, conversation memory, and tool calling to answer questions with more current and relevant context.

The app uses the Hugging Face Inference Providers OpenAI-compatible API. By default, it uses `meta-llama/Llama-3.1-8B-Instruct:cheapest`.

## Features

- Live web search with DuckDuckGo
- Local RAG over `.txt` and `.md` files in `docs/`
- Short-lived conversation memory for a terminal session
- Hugging Face-hosted chat model support
- Optional spoken prompts using the local MLX Whisper on Apple Silicon Macs
- Tool calling for:
  - Currency exchange and conversion
  - Current weather for named places or coordinates, using °F in North America and °C elsewhere
  - Safe mathematical expressions
  - Length, weight, and temperature conversions
  - Current date and time in IANA time zones
  - Wikipedia summaries
- Automatic source information in replies
- Source references appended when web results or local documents are provided
- Unit-tested helper functions and graph setup

## How It Works

Every message enters a LangGraph workflow:

1. The latest user message is sent to the web-search and document-retrieval nodes.
2. Search results and relevant local document chunks are collected.
3. The chatbot model receives the context and returns a response.
4. If the model requests a tool, LangGraph runs the tool and sends the result back to the model.
5. LangGraph's in-memory checkpointer keeps conversation context under the CLI thread ID.

```mermaid
flowchart TD
    Start([Start]) --> Flags[Parse --voice and --speak]
    Flags --> Setup[Load configuration; create model, tools, retriever, and graph]
    Setup --> VoiceMode{--voice enabled?}
    VoiceMode -->|Yes| LoadWhisper[Resolve cached local MLX Whisper Tiny model]
    VoiceMode -->|No| InputMode
    LoadWhisper --> InputMode{Choose input method}

    InputMode -->|Typed| Typed[/Read typed prompt/]
    InputMode -->|Spoken| Mic[Capture microphone audio]
    Mic --> Recognize[Recognize speech and print partial transcript]
    Recognize --> StopListening{3 seconds of silence or Ctrl+C?}
    StopListening -->|No| Recognize
    StopListening -->|Yes| Transcript[/Submit final transcript/]

    Typed --> CheckInput{Empty, quit, or prompt?}
    Transcript --> CheckInput
    CheckInput -->|Empty| InputMode
    CheckInput -->|quit or exit| End([Exit])
    CheckInput -->|Prompt| GraphTurn

    subgraph GraphTurn[LangGraph turn]
        UserMessage[User prompt] --> Search[Web search]
        UserMessage --> Retrieve[Local document retrieval]
        Search --> Model[Chat model]
        Retrieve --> Model
        Model --> ToolDecision{Tool call requested?}
        ToolDecision -->|Yes| RunTool[Run tool]
        RunTool --> Model
        ToolDecision -->|No| ModelReply[Model reply]
    end

    ModelReply --> WeatherResult{Successful weather tool result?}
    WeatherResult -->|Yes| FormatWeather[Format structured weather result and Open-Meteo source]
    WeatherResult -->|No| WeatherQuery{Weather question?}
    WeatherQuery -->|Yes| Location{Location in prompt?}
    Location -->|Yes| DirectWeather[Fetch weather for named location]
    Location -->|No| AskLocation[Ask user for a location]
    WeatherQuery -->|No| FormatReply[Use model reply and append available sources]

    FormatWeather --> Print[Print full reply]
    DirectWeather --> Print
    AskLocation --> Print
    FormatReply --> Print
    Print --> SpeakMode{--speak enabled?}
    SpeakMode -->|No| InputMode
    SpeakMode -->|Yes| Speak[Speak answer; omit Sources section]
    Speak --> StopSpeech{Ctrl+C pressed?}
    StopSpeech -->|Yes| InputMode
    StopSpeech -->|No, finished| InputMode
```

## Requirements

- Python 3.12 or newer
- [uv](https://docs.astral.sh/uv/getting-started/installation/) for dependency and environment management
- A Hugging Face account
- A Hugging Face token with access to Inference Providers
- Internet access for search and API-backed tools

Project dependencies and development tools are declared in [`pyproject.toml`](pyproject.toml) and locked in [`uv.lock`](uv.lock).

## Installation

Clone the repository and enter the project directory:

```bash
git clone https://github.com/<your-username>/<your-repository>.git
cd <your-repository>
```

Install the project and its dependencies:

```bash
uv sync
```

`uv sync` creates `.venv` and installs the dependencies from `uv.lock`, including the development dependency group for tests. The required Python version is read from `.python-version`.

## Configuration

Create a `.env` file inside `fluffy_chatbot/`:

```dotenv
HF_TOKEN=your_hugging_face_token
# Optional:
HF_MODEL=meta-llama/Llama-3.1-8B-Instruct:cheapest
```

`HF_TOKEN` is required. `HF_MODEL` is optional and defaults to the configured cheapest Llama 3.1 8B model.

You can also set the variables in your shell:

```bash
export HF_TOKEN="your_hugging_face_token"
export HF_MODEL="meta-llama/Llama-3.1-8B-Instruct:cheapest"
# Optional path to a local MLX Whisper model directory:
export WHISPER_MODEL="$HOME/models/whisper-base.en-mlx"
```

> Never commit `.env` or expose your Hugging Face token in source code or screenshots.

## Run the Chatbot

From the repository root, run:

```bash
uv run python fluffy_chatbot/chatbot.py
```

Example session:

```text
Using model: meta-llama/Llama-3.1-8B-Instruct:cheapest
LangGraph chatbot. Type a message, or 'quit' to exit.
You: What is the capital of France?
Bot: The capital of France is Paris.
You: quit
```

Type `quit`, `exit`, or press `Ctrl+C` to stop the application.

To have the chatbot read each reply aloud using an offline system voice, run:

```bash
uv run python fluffy_chatbot/chatbot.py --speak
```

The `--speak` option uses macOS's built-in `say` command on macOS and `pyttsx3` on other platforms. Press `Ctrl+C` while a reply is being spoken to stop that reply and continue chatting; at the input prompt, `Ctrl+C` exits the chatbot. Speech is generated locally and isn't sent to an online service. Without `--speak`, replies are displayed as text only.

To speak prompts into the chatbot instead of typing them on an Apple Silicon Mac, run:

```bash
uv run python fluffy_chatbot/chatbot.py --voice
```

Voice prompts use the MLX Whisper Tiny checkpoint, `mlx-community/whisper-tiny`, resolved from the local Hugging Face model cache. Audio transcription runs locally; model IDs are not downloaded by the chatbot. Interim decoding begins about every two seconds while speaking, and newly recognized text is streamed to the prompt line when each pass completes. If Whisper revises earlier words, the displayed line is corrected. The prompt is submitted after three seconds of silence. Press `Ctrl+C` to finish and submit it early. Say `quit` or `exit` to leave voice mode. Combine `--voice` and `--speak` for a spoken conversation:

```bash
uv run python fluffy_chatbot/chatbot.py --voice --speak
```

The default speech model is the cached local snapshot of `mlx-community/whisper-tiny` (MLX Whisper Tiny); it does not download model files. To use a different local MLX Whisper model directory, set `WHISPER_MODEL` or pass `--voice-model /path/to/model`:

```bash
uv run python fluffy_chatbot/chatbot.py --voice --voice-model /path/to/whisper-model
```

## Live Speech to Text

```bash
uv run python fluffy_chatbot/speech_to_text.py
```

The script transcribes microphone audio locally and streams newly recognized text to the prompt line as interim transcriptions complete. If Whisper revises earlier words, the displayed line is corrected. Press `Ctrl+C` to finish the current utterance. The default model must already be present in the Hugging Face model cache; otherwise, the script reports an error instead of downloading it. You can also provide any local MLX model directory:

```bash
uv run python fluffy_chatbot/speech_to_text.py --model /path/to/whisper-model
```

Set `WHISPER_MODEL` to the local model directory to use it by default. Hugging Face model IDs are not accepted, and speech recognition never downloads model files. Grant microphone access to your terminal or editor if macOS asks. Voice input requires an Apple Silicon Mac. Use `uv run python fluffy_chatbot/speech_to_text.py --list-devices` to see available microphones, or `--device ID` to select one.

For a separate native C++ version that can be built on macOS, see the `audio_module` [directory](audio_module/). This uses whisper.cpp with Apple Metal GPU acceleration for real-time microphone transcription. Built with CMake and includes .gitignore for the build folder.

## Example Prompts

```text
What are the latest developments in renewable energy?
What does the company policy say about remote work?
Convert 100 EUR to USD.
What is the current weather in Kathmandu, Nepal?
What is the weather at latitude 27.7172 and longitude 85.324?
Calculate sqrt(144) + 3**2.
Convert 25 miles to kilometers.
What time is it in Kathmandu?
Summarize the Wikipedia article for Mount Everest.
```

## Adding Local Documents

Place `.txt` or `.md` files in [`fluffy_chatbot/docs/`](fluffy_chatbot/docs/). The retriever loads these files at startup and splits them into overlapping text chunks.

The included [`company-policy.txt`](fluffy_chatbot/docs/company-policy.txt) demonstrates document retrieval with a small set of HR policies.

## Tests

The test suite uses mocked network and model dependencies, so it does not require `HF_TOKEN` or live API calls.

From the repository root, run:

```bash
uv run pytest fluffy_chatbot
```

Or run a specific test module:

```bash
uv run pytest fluffy_chatbot/test_chatbot.py
```

## Project Structure

```text
fluffy_sandbox/
├── README.md
├── pyproject.toml
├── uv.lock
├── .python-version
├── audio/
│   └── README.md
└── fluffy_chatbot/
    ├── chatbot.py
    ├── speech_to_text.py
    ├── test_chatbot.py
    ├── test_speech_to_text.py
    └── docs/
        └── company-policy.txt
```

## Dependencies

- [LangGraph](https://langchain-ai.github.io/langgraph/) - agent workflow and memory
- [LangChain Core](https://python.langchain.com/docs/concepts/) - chat messages and tools
- [LangChain OpenAI](https://python.langchain.com/docs/integrations/chat/openai/) - OpenAI-compatible model integration
- [DuckDuckGo Search](https://pypi.org/project/ddgs/) - web search
- [python-dotenv](https://pypi.org/project/python-dotenv/) - environment-variable loading
- [pyttsx3](https://pypi.org/project/pyttsx3/) - offline speech output
- [MLX Whisper](https://github.com/ml-explore/mlx-examples/tree/main/whisper) and [sounddevice](https://python-sounddevice.readthedocs.io/) - local speech recognition on Apple Silicon Macs

External weather, exchange-rate, and Wikipedia services are contacted only when their respective tools are used.

## Limitations

- Conversation memory is held in memory and resets when the process exits.
- Web-search and external-tool results depend on third-party service availability.
- Local retrieval uses simple keyword overlap rather than embeddings or a vector database.
- Model and tool results can be incomplete or incorrect and should be verified for important decisions.
- Inference-provider pricing and model availability can change.

## Contributing

Contributions are welcome. Please open an issue to discuss substantial changes, add or update tests for behavior changes, and run the test suite before submitting a pull request.

## About This Project

This is a personal hobby project built with **LangChain** and **LangGraph** to explore Retrieval-Augmented Generation (RAG) workflows. It is shared for learning and experimentation purposes and is not intended for production use.

## License

This project is licensed under the [MIT License](LICENSE).
