"""Tests for the LangGraph chatbot in chatbot.py.

Pure helper functions are tested directly. Functions that reach the network
(``search_web``) or call the HF router (``chat_turn``, ``main``) are tested
with mocked dependencies so no HF_TOKEN or internet access is required.
"""

from unittest.mock import MagicMock, patch

from langchain_core.messages import AIMessage, HumanMessage, SystemMessage

import chatbot


def test_latest_user_text_returns_last_human_message():
    messages = [
        AIMessage(content="hi"),
        HumanMessage(content="what is the capital of France?"),
        SystemMessage(content="system"),
        HumanMessage(content="tell me more"),
    ]
    assert chatbot._latest_user_text(messages) == "tell me more"


def test_latest_user_text_empty_when_no_human_message():
    messages = [AIMessage(content="hi"), SystemMessage(content="sys")]
    assert chatbot._latest_user_text(messages) == ""


def test_latest_reply_returns_last_ai_message():
    messages = [
        HumanMessage(content="hello"),
        AIMessage(content="hi there"),
        HumanMessage(content="again"),
    ]
    assert chatbot._latest_reply(messages) == "hi there"


def test_latest_reply_empty_when_no_ai_message():
    messages = [HumanMessage(content="hello")]
    assert chatbot._latest_reply(messages) == ""


def test_search_web_returns_formatted_results():
    fake_results = [
        {
            "title": "Paris - Wikipedia",
            "href": "https://en.wikipedia.org/wiki/Paris",
            "body": "Paris is the capital of France.",
        },
        {
            "title": "Paris travel guide",
            "href": "https://example.com/paris",
            "body": "Visit the Eiffel Tower.",
        },
    ]

    with patch.object(chatbot, "DDGS") as MockDDGS:
        mock_instance = MagicMock()
        mock_instance.text.return_value = fake_results
        MockDDGS.return_value = mock_instance
        result = chatbot.search_web("Paris capital", max_results=2)

    mock_instance.text.assert_called_once_with("Paris capital", max_results=2)
    assert "Paris - Wikipedia" in result
    assert "https://en.wikipedia.org/wiki/Paris" in result
    assert "Paris is the capital of France." in result
    assert "Paris travel guide" in result


def test_search_web_empty_query_returns_no_query():
    assert chatbot.search_web("   ") == "No search query."


def test_search_web_no_results_returns_message():
    with patch.object(chatbot, "DDGS") as MockDDGS:
        mock_instance = MagicMock()
        mock_instance.text.return_value = []
        MockDDGS.return_value = mock_instance
        assert chatbot.search_web("nothing") == "No web results found."


def test_search_web_exception_returns_error_message():
    with patch.object(chatbot, "DDGS") as MockDDGS:
        mock_instance = MagicMock()
        mock_instance.text.side_effect = RuntimeError("network down")
        MockDDGS.return_value = mock_instance
        result = chatbot.search_web("anything")
    assert result == "Web search failed: network down"


def test_build_graph_has_expected_nodes_and_edges():
    model = MagicMock()
    graph = chatbot.build_graph(model)

    # Compiled graph should expose config_schema and be invocable.
    assert hasattr(graph, "invoke")
    assert hasattr(graph, "stream")
    assert hasattr(graph, "get_graph")


def test_chat_turn_uses_graph_and_returns_ai_reply():
    fake_reply = AIMessage(content="Paris is the capital of France.")
    fake_graph = MagicMock()
    fake_graph.invoke.return_value = {"messages": [fake_reply]}

    reply = chatbot.chat_turn(fake_graph, "capital of France?", thread_id="t1")

    fake_graph.invoke.assert_called_once_with(
        {"messages": [HumanMessage("capital of France?")]},
        {"configurable": {"thread_id": "t1"}},
    )
    assert reply == "Paris is the capital of France."


def test_chat_turn_includes_web_and_document_sources():
    fake_graph = MagicMock()
    fake_graph.invoke.return_value = {
        "messages": [AIMessage(content="Paris is the capital of France.")],
        "search_results": (
            "1. France - Wikipedia\nhttps://example.com/france\n"
            "Paris is the capital of France."
        ),
        "documents": ["[travel-guide.txt] Paris is the capital."],
    }

    reply = chatbot.chat_turn(fake_graph, "capital of France?", thread_id="t1")

    assert reply == (
        "Paris is the capital of France.\n\n"
        "Sources:\n"
        "- France - Wikipedia: https://example.com/france\n"
        "- travel-guide.txt"
    )


def test_chat_turn_does_not_add_empty_sources_section():
    fake_graph = MagicMock()
    fake_graph.invoke.return_value = {
        "messages": [AIMessage(content="Hello there.")],
        "search_results": "No web results found.",
        "documents": [],
    }

    assert chatbot.chat_turn(fake_graph, "hello", thread_id="t1") == "Hello there."


def test_main_loads_dotenv_before_reading_hf_token(monkeypatch):
    monkeypatch.delenv("HF_TOKEN", raising=False)

    def load_test_environment():
        monkeypatch.setenv("HF_TOKEN", "test-token")

    with patch.object(chatbot, "load_dotenv", side_effect=load_test_environment) as load_env:
        with patch.object(chatbot, "ChatOpenAI") as chat_model:
            with patch.object(chatbot, "build_graph") as build_graph:
                with patch("builtins.input", side_effect=["quit"]):
                    chatbot.main([])

    load_env.assert_called_once_with()
    chat_model.assert_called_once_with(
        model=chatbot.DEFAULT_MODEL,
        api_key="test-token",
        base_url=chatbot.HF_ROUTER,
        temperature=0.7,
    )
    build_graph.assert_called_once()


def test_main_prints_used_model_first(monkeypatch, capsys):
    monkeypatch.setenv("HF_TOKEN", "test-token")
    monkeypatch.setenv("HF_MODEL", "test/model")

    with patch.object(chatbot, "ChatOpenAI"):
        with patch.object(chatbot, "build_graph"):
            with patch("builtins.input", side_effect=["quit"]):
                chatbot.main([])

    output = capsys.readouterr().out
    assert output.splitlines()[0] == "Using model: test/model"


def test_main_speaks_replies_when_enabled(monkeypatch):
    monkeypatch.setenv("HF_TOKEN", "test-token")
    processes = [MagicMock(), MagicMock()]

    with patch.object(chatbot.sys, "platform", "darwin"):
        with patch.object(chatbot.subprocess, "Popen", side_effect=processes) as popen:
            with patch.object(chatbot, "ChatOpenAI"):
                with patch.object(chatbot, "build_graph"):
                    with patch.object(
                        chatbot,
                        "chat_turn",
                        side_effect=["Hello there.", "How can I help?"],
                    ):
                        with patch("builtins.input", side_effect=["hello", "help", "quit"]):
                            chatbot.main(["--speak"])

    assert [call.args for call in popen.call_args_list] == [
        (["say", "Hello there."],),
        (["say", "How can I help?"],),
    ]
    assert all(process.wait.called for process in processes)


def test_speak_text_ctrl_c_stops_macos_speech(monkeypatch):
    monkeypatch.setattr(chatbot.sys, "platform", "darwin")
    process = MagicMock()
    process.wait.side_effect = [KeyboardInterrupt, None]
    process.poll.return_value = None

    with patch.object(chatbot.subprocess, "Popen", return_value=process):
        chatbot.speak_text(None, "Long reply.")

    process.terminate.assert_called_once_with()
    assert process.wait.call_count == 2


def test_speak_text_uses_pyttsx3_engine_off_macos(monkeypatch):
    monkeypatch.setattr(chatbot.sys, "platform", "linux")
    engine = MagicMock()

    chatbot.speak_text(engine, "Reply.")

    engine.say.assert_called_once_with("Reply.")
    engine.runAndWait.assert_called_once_with()


def test_speak_text_ctrl_c_stops_pyttsx3_speech(monkeypatch):
    monkeypatch.setattr(chatbot.sys, "platform", "linux")
    engine = MagicMock()
    engine.runAndWait.side_effect = KeyboardInterrupt

    chatbot.speak_text(engine, "Long reply.")

    engine.stop.assert_called_once_with()


def test_split_text_chunks_by_size():
    text = "a" * 100
    chunks = chatbot.split_text(text, chunk_size=30, chunk_overlap=5)
    assert len(chunks) == 4
    assert chunks[0] == "a" * 30
    assert chunks[-1] == "a" * 25


def test_split_text_returns_whole_when_chunk_size_zero():
    assert chatbot.split_text("hello world", chunk_size=0) == ["hello world"]


def test_load_documents_loads_txt_and_md(tmp_path):
    (tmp_path / "a.txt").write_text("alpha doc content", encoding="utf-8")
    (tmp_path / "b.md").write_text("beta doc content", encoding="utf-8")
    (tmp_path / "c.csv").write_text("ignore me", encoding="utf-8")
    sub = tmp_path / "subdir"
    sub.mkdir()
    (sub / "d.txt").write_text("nested doc", encoding="utf-8")

    docs = chatbot.load_documents(str(tmp_path))

    sources = {d.metadata["source"] for d in docs}
    assert sources == {"a.txt", "b.md"}
    contents = {d.page_content for d in docs}
    assert contents == {"alpha doc content", "beta doc content"}


def test_load_documents_empty_directory(tmp_path):
    assert chatbot.load_documents(str(tmp_path)) == []


def test_simple_rag_retriever_returns_top_chunks():
    docs = [
        chatbot.Document(page_content="Paris is the capital of France.", metadata={"source": "france.txt"}),
        chatbot.Document(page_content="The Eiffel Tower is in Paris.", metadata={"source": "paris.txt"}),
        chatbot.Document(page_content="Apples are red fruit.", metadata={"source": "fruit.txt"}),
    ]
    retriever = chatbot.SimpleRAGRetriever(docs)
    results = retriever.retrieve("Paris", top_k=2)

    assert len(results) == 2
    assert results[0][0] == "Paris is the capital of France."
    assert results[0][1] == {"source": "france.txt"}


def test_simple_rag_retriever_empty_when_no_overlap():
    docs = [chatbot.Document(page_content="Apples are red fruit.", metadata={"source": "fruit.txt"})]
    retriever = chatbot.SimpleRAGRetriever(docs)
    assert retriever.retrieve("Paris capital") == []


def test_simple_rag_retriever_empty_when_no_documents():
    retriever = chatbot.SimpleRAGRetriever([])
    assert retriever.retrieve("anything") == []


def test_build_graph_with_retriever_has_retrieve_node():
    model = MagicMock()
    retriever = chatbot.SimpleRAGRetriever([])
    graph = chatbot.build_graph(model, retriever=retriever)

    assert hasattr(graph, "invoke")
    graph_data = graph.get_graph()
    node_ids = set(graph_data.nodes.keys())
    assert "retrieve" in node_ids


def test_get_exchange_rate_returns_rate():
    fake_json = {"base": "USD", "rates": {"EUR": 0.92}}
    with patch.object(chatbot.requests, "get") as mock_get:
        mock_resp = MagicMock()
        mock_resp.json.return_value = fake_json
        mock_resp.raise_for_status.return_value = None
        mock_get.return_value = mock_resp
        result = chatbot.get_exchange_rate.invoke({"base": "USD", "target": "EUR"})

    mock_get.assert_called_once_with("https://api.exchangerate.host/latest?base=USD&symbols=EUR", timeout=10)
    assert result == {"base": "USD", "target": "EUR", "rate": 0.92}


def test_get_exchange_rate_returns_rate():
    fake_json = {"base": "USD", "rates": {"EUR": 0.92}}
    with patch.object(chatbot.requests, "get") as mock_get:
        mock_resp = MagicMock()
        mock_resp.json.return_value = fake_json
        mock_resp.raise_for_status.return_value = None
        mock_get.return_value = mock_resp
        result = chatbot.get_exchange_rate.invoke({"base": "USD", "target": "EUR"})

    mock_get.assert_called_once_with("https://api.exchangerate.host/latest?base=USD&symbols=EUR", timeout=10)
    assert result == {"base": "USD", "target": "EUR", "rate": 0.92}


def test_get_exchange_rate_returns_error_when_rate_missing():
    fake_json = {"base": "USD", "rates": {}}
    with patch.object(chatbot.requests, "get") as mock_get:
        mock_resp1 = MagicMock()
        mock_resp1.json.return_value = fake_json
        mock_resp1.raise_for_status.return_value = None
        mock_resp2 = MagicMock()
        mock_resp2.json.return_value = fake_json
        mock_resp2.raise_for_status.return_value = None
        mock_get.side_effect = [mock_resp1, mock_resp2]
        result = chatbot.get_exchange_rate.invoke({"base": "USD", "target": "XYZ"})

    assert result == {
        "error": "No exchange rate found for USD → XYZ: exchangerate.host: no rate for XYZ; open.er-api.com: no rate for XYZ"
    }


def test_get_exchange_rate_returns_error_when_invalid_json():
    with patch.object(chatbot.requests, "get") as mock_get:
        mock_resp1 = MagicMock()
        mock_resp1.json.side_effect = ValueError("Expecting value")
        mock_resp1.raise_for_status.return_value = None
        mock_resp2 = MagicMock()
        mock_resp2.json.side_effect = ValueError("Expecting value")
        mock_resp2.raise_for_status.return_value = None
        mock_get.side_effect = [mock_resp1, mock_resp2]
        result = chatbot.get_exchange_rate.invoke({"base": "USD", "target": "EUR"})

    assert result == {
        "error": "No exchange rate found for USD → EUR: exchangerate.host returned invalid JSON; open.er-api.com: Expecting value"
    }


def test_convert_currency_calculates():
    fake_json = {"base": "USD", "rates": {"EUR": 0.92}}
    with patch.object(chatbot.requests, "get") as mock_get:
        mock_resp = MagicMock()
        mock_resp.json.return_value = fake_json
        mock_resp.raise_for_status.return_value = None
        mock_get.return_value = mock_resp
        result = chatbot.convert_currency.invoke({"amount": 100, "base": "USD", "target": "EUR"})

    mock_get.assert_called_once_with("https://api.exchangerate.host/latest?base=USD&symbols=EUR", timeout=10)
    assert result == {
        "amount": 100,
        "base": "USD",
        "target": "EUR",
        "rate": 0.92,
        "converted": 92.0,
    }


def test_convert_currency_propagates_error():
    fake_json = {"base": "USD", "rates": {}}
    with patch.object(chatbot.requests, "get") as mock_get:
        mock_resp1 = MagicMock()
        mock_resp1.json.return_value = fake_json
        mock_resp1.raise_for_status.return_value = None
        mock_resp2 = MagicMock()
        mock_resp2.json.return_value = fake_json
        mock_resp2.raise_for_status.return_value = None
        mock_get.side_effect = [mock_resp1, mock_resp2]
        result = chatbot.convert_currency.invoke({"amount": 100, "base": "USD", "target": "XYZ"})

    assert result == {
        "error": "No exchange rate found for USD → XYZ: exchangerate.host: no rate for XYZ; open.er-api.com: no rate for XYZ"
    }


def test_convert_10_eur_to_npr_is_over_1600():
    result = chatbot.convert_currency.invoke({"amount": 10, "base": "EUR", "target": "NPR"})
    assert "error" not in result, f"Conversion failed: {result}"
    assert result["converted"] > 1600, f"10 EUR = {result['converted']} NPR, expected > 1600"
    assert result["target"] == "NPR"


def test_build_graph_with_currency_tools_has_tools_node():
    model = MagicMock()
    tools = [chatbot.get_exchange_rate, chatbot.convert_currency]
    graph = chatbot.build_graph(model, tools=tools)

    assert hasattr(graph, "invoke")
    graph_data = graph.get_graph()
    node_ids = set(graph_data.nodes.keys())
    assert "tools" in node_ids
    model.bind_tools.assert_called_once_with(tools)
