# Fluffy Chatbot

Fluffy Chatbot is a terminal-based AI assistant built with LangGraph and LangChain. It combines live web search, local document retrieval, conversation memory, and tool calling to answer questions with more current and relevant context.

The app uses the Hugging Face Inference Providers OpenAI-compatible API. By default, it uses `meta-llama/Llama-3.1-8B-Instruct:cheapest`.

## Features

- Live web search with DuckDuckGo
- Local RAG over `.txt` and `.md` files in `docs/`
- Short-lived conversation memory for a terminal session
- Hugging Face-hosted chat model support
- Tool calling for:
  - Currency exchange and conversion
  - Current weather
  - Safe mathematical expressions
  - Length, weight, and temperature conversions
  - Current date and time in IANA time zones
  - Wikipedia summaries
- Automatic source information in replies
- Unit-tested helper functions and graph setup

## How It Works

Every message enters a LangGraph workflow:

1. The latest user message is sent to the web-search and document-retrieval nodes.
2. Search results and relevant local document chunks are collected.
3. The chatbot model receives the context and returns a response.
4. If the model requests a tool, LangGraph runs the tool and sends the result back to the model.
5. LangGraph's in-memory checkpointer keeps conversation context under the CLI thread ID.

## Requirements

- Python 3.10 or newer
- A Hugging Face account
- A Hugging Face token with access to Inference Providers
- Internet access for search and API-backed tools

The Python dependencies are listed in [`fluffy_chatbot/requirements.txt`](fluffy_chatbot/requirements.txt).

## Installation

Clone the repository and enter the project directory:

```bash
git clone https://github.com/<your-username>/<your-repository>.git
cd <your-repository>/fluffy_chatbot
```

Create and activate a virtual environment:

```bash
python3 -m venv .venv
source .venv/bin/activate
```

Install dependencies:

```bash
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python -m pip install pytest
```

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
```

> Never commit `.env` or expose your Hugging Face token in source code or screenshots.

## Run the Chatbot

From the `fluffy_chatbot` directory, run:

```bash
python chatbot.py
```

Example session:

```text
LangGraph chatbot (meta-llama/Llama-3.1-8B-Instruct:cheapest). Type a message, or 'quit' to exit.
You: What is the capital of France?
Bot: The capital of France is Paris.
You: quit
```

Type `quit`, `exit`, or press `Ctrl+C` to stop the application.

## Example Prompts

```text
What are the latest developments in renewable energy?
What does the company policy say about remote work?
Convert 100 EUR to USD.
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

From `fluffy_chatbot/`, run:

```bash
pytest
```

Or run the test module directly:

```bash
python -m pytest test_chatbot.py
```

## Project Structure

```text
fluffy_sandbox/
├── README.md
└── fluffy_chatbot/
    ├── chatbot.py             # CLI, LangGraph workflow, tools, and RAG
    ├── test_chatbot.py        # Unit tests
    ├── requirements.txt       # Python dependencies
    ├── .gitignore
    └── docs/
        └── company-policy.txt  # Example local knowledge document
```

## Dependencies

- [LangGraph](https://langchain-ai.github.io/langgraph/) - agent workflow and memory
- [LangChain Core](https://python.langchain.com/docs/concepts/) - chat messages and tools
- [LangChain OpenAI](https://python.langchain.com/docs/integrations/chat/openai/) - OpenAI-compatible model integration
- [DuckDuckGo Search](https://pypi.org/project/ddgs/) - web search
- [python-dotenv](https://pypi.org/project/python-dotenv/) - environment-variable loading

External weather, exchange-rate, and Wikipedia services are contacted only when their respective tools are used.

## Limitations

- Conversation memory is held in memory and resets when the process exits.
- Web-search and external-tool results depend on third-party service availability.
- Local retrieval uses simple keyword overlap rather than embeddings or a vector database.
- Model and tool results can be incomplete or incorrect and should be verified for important decisions.
- Inference-provider pricing and model availability can change.

## Publishing on GitHub

Before publishing:

1. Remove local secrets and confirm `.env` is ignored.
2. Remove local virtual environments and caches:

   ```bash
   rm -rf fluffy_chatbot/.venv fluffy_chatbot/.pytest_cache fluffy_chatbot/__pycache__
   ```

3. Review the included policy document if it is organization-specific.
4. Add a license if you want to specify how others may use your code.
5. Commit and push the repository.

Example:

```bash
git init
git add .
git commit -m "Initial commit: add Fluffy Chatbot"
git branch -M main
git remote add origin https://github.com/<your-username>/<your-repository>.git
git push -u origin main
```

## Contributing

Contributions are welcome. Please open an issue to discuss substantial changes, add or update tests for behavior changes, and run the test suite before submitting a pull request.

## License

This project is licensed under the [MIT License](LICENSE).
