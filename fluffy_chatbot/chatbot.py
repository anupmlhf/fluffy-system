"""A small terminal chatbot built with LangGraph.

Each turn searches the web for the user's message, then calls a chat model
with those results so the reply can use current information. A checkpointer
keeps the conversation for the session.

The model is called through the Hugging Face Inference Providers router
(https://router.huggingface.co/v1). The default is Llama 3.1 8B Instruct,
the lowest-priced chat model on that catalog, with the ":cheapest" suffix
so the router sends the request to the lowest-priced provider (currently
about $0.02 per million input tokens and $0.04 per million output tokens).

Requires HF_TOKEN. Optional: HF_MODEL.
"""

import argparse
import ast
import json
import math
import os
import re
import subprocess
import sys
from dataclasses import dataclass, field
from datetime import datetime, timezone
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

import requests
from ddgs import DDGS
from dotenv import load_dotenv
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, SystemMessage, ToolMessage
from langchain_core.tools import tool
from langchain_openai import ChatOpenAI
from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, START, MessagesState, StateGraph
from langgraph.prebuilt import ToolNode
from typing_extensions import NotRequired

HF_ROUTER = "https://router.huggingface.co/v1"
# Cheapest conversational model on Hugging Face Inference Providers.
DEFAULT_MODEL = "meta-llama/Llama-3.1-8B-Instruct:cheapest"

SYSTEM_PROMPT = (
    "You are a friendly, concise chatbot. Use supplied web results and local "
    "documents when relevant; cite their titles or filenames inline and never "
    "invent citations. Use tools for live information. For current weather in "
    "a named place, call get_weather_for_location; for coordinates, call "
    "get_weather. Do not guess current weather or answer it from general "
    "knowledge. If no location is given or the location is ambiguous, ask the "
    "user to clarify. For location or coordinate lookups, use get_location. "
    "When reporting weather, include the resolved location, current conditions, "
    "and temperature exactly as returned, including its unit; do not omit or "
    "convert the unit. Identify Open-Meteo as the weather data source. If a "
    "weather or location tool returns an error or no data, explain that instead "
    "of guessing. For other questions not covered by relevant sources or tools, "
    "answer from general knowledge."
)

MAX_RESULTS = 5
DOCS_DIR = os.path.join(os.path.dirname(__file__), "docs")


@dataclass
class Document:
    page_content: str
    metadata: dict = field(default_factory=dict)


def load_documents(directory: str) -> list[Document]:
    documents = []
    for filename in sorted(os.listdir(directory)):
        path = os.path.join(directory, filename)
        if not os.path.isfile(path):
            continue
        if not filename.endswith((".txt", ".md")):
            continue
        with open(path, encoding="utf-8") as f:
            documents.append(Document(page_content=f.read(), metadata={"source": filename}))
    return documents


def split_text(text: str, chunk_size: int = 500, chunk_overlap: int = 50) -> list[str]:
    if chunk_size <= 0:
        return [text]
    chunks = []
    start = 0
    while start < len(text):
        end = min(start + chunk_size, len(text))
        chunks.append(text[start:end])
        if end >= len(text):
            break
        start = end - chunk_overlap
        if start < 0:
            start = 0
    return chunks


class SimpleRAGRetriever:
    def __init__(self, documents: list[Document]):
        self.chunks: list[tuple[str, dict]] = []
        for doc in documents:
            for chunk in split_text(doc.page_content):
                self.chunks.append((chunk, doc.metadata))

    def retrieve(self, query: str, top_k: int = 4) -> list[tuple[str, dict]]:
        if not self.chunks:
            return []
        query_terms = set(re.findall(r"\w+", query.lower()))
        scored = []
        for chunk, metadata in self.chunks:
            chunk_terms = set(re.findall(r"\w+", chunk.lower()))
            overlap = len(query_terms & chunk_terms)
            if overlap > 0:
                scored.append((overlap, chunk, metadata))
        scored.sort(key=lambda x: x[0], reverse=True)
        return [(chunk, metadata) for _, chunk, metadata in scored[:top_k]]


class State(MessagesState):
    search_results: NotRequired[str]
    documents: NotRequired[list[str]]


def _latest_user_text(messages: list[BaseMessage]) -> str:
    for message in reversed(messages):
        if isinstance(message, HumanMessage):
            content = message.content
            if isinstance(content, str):
                return content
            return " ".join(
                block.get("text", "") if isinstance(block, dict) else str(block)
                for block in content
            )
    return ""


def search_web(query: str, max_results: int = MAX_RESULTS) -> str:
    """Return a plain-text list of web results for the user's message."""
    query = query.strip()
    if not query:
        return "No search query."
    try:
        results = DDGS().text(query, max_results=max_results)
    except Exception as exc:
        return f"Web search failed: {exc}"
    if not results:
        return "No web results found."

    lines = []
    for index, item in enumerate(results, start=1):
        title = item.get("title") or "Untitled"
        url = item.get("href") or ""
        snippet = (item.get("body") or "").strip()
        lines.append(f"{index}. {title}\n{url}\n{snippet}")
    return "\n\n".join(lines)


@tool
def get_exchange_rate(base: str, target: str) -> dict:
    """Look up the current exchange rate from base currency to target currency.

    Args:
        base: The source currency code (e.g. "USD").
        target: The target currency code (e.g. "EUR").
    """
    base = base.upper()
    target = target.upper()
    errors = []

    # Primary: exchangerate.host
    try:
        url = f"https://api.exchangerate.host/latest?base={base}&symbols={target}"
        resp = requests.get(url, timeout=10)
        resp.raise_for_status()
        try:
            data = resp.json()
        except ValueError:
            errors.append("exchangerate.host returned invalid JSON")
            data = None
        if data:
            rate = data.get("rates", {}).get(target)
            if rate is not None:
                return {"base": base, "target": target, "rate": rate}
            errors.append(f"exchangerate.host: no rate for {target}")
    except Exception as exc:
        errors.append(f"exchangerate.host: {exc}")

    # Fallback: open.er-api.com (free, no API key, supports NPR)
    try:
        url = f"https://open.er-api.com/v6/latest/{base}"
        resp = requests.get(url, timeout=10)
        resp.raise_for_status()
        data = resp.json()
        rate = data.get("rates", {}).get(target)
        if rate is not None:
            return {"base": base, "target": target, "rate": rate}
        errors.append(f"open.er-api.com: no rate for {target}")
    except Exception as exc:
        errors.append(f"open.er-api.com: {exc}")

    return {"error": f"No exchange rate found for {base} → {target}: {'; '.join(errors)}"}


@tool
def convert_currency(amount: float, base: str, target: str) -> dict:
    """Convert an amount from one currency to another using the current exchange rate.

    Args:
        amount: The amount to convert.
        base: The source currency code (e.g. "USD").
        target: The target currency code (e.g. "EUR").
    """
    rate_info = get_exchange_rate.invoke({"base": base, "target": target})
    if "error" in rate_info:
        return rate_info
    converted = amount * rate_info["rate"]
    return {
        "amount": amount,
        "base": rate_info["base"],
        "target": rate_info["target"],
        "rate": rate_info["rate"],
        "converted": round(converted, 4),
    }


WEATHER_CODE_DESCRIPTIONS = {
    0: "Clear sky",
    1: "Mainly clear",
    2: "Partly cloudy",
    3: "Overcast",
    45: "Fog",
    48: "Depositing rime fog",
    51: "Light drizzle",
    53: "Moderate drizzle",
    55: "Dense drizzle",
    56: "Light freezing drizzle",
    57: "Dense freezing drizzle",
    61: "Slight rain",
    63: "Moderate rain",
    65: "Heavy rain",
    66: "Light freezing rain",
    67: "Heavy freezing rain",
    71: "Slight snow fall",
    73: "Moderate snow fall",
    75: "Heavy snow fall",
    77: "Snow grains",
    80: "Slight rain showers",
    81: "Moderate rain showers",
    82: "Violent rain showers",
    85: "Slight snow showers",
    86: "Heavy snow showers",
    95: "Thunderstorm",
    96: "Thunderstorm with slight hail",
    99: "Thunderstorm with heavy hail",
}
FAHRENHEIT_COUNTRY_CODES = {
    "AG", "AI", "AW", "BB", "BL", "BM", "BQ", "BS", "BZ", "CA", "CR", "CU",
    "CW", "DM", "DO", "GD", "GL", "GP", "GT", "HN", "HT", "JM", "KN", "KY",
    "LC", "MF", "MQ", "MS", "MX", "NI", "PA", "PM", "PR", "SX", "SV", "TC",
    "TT", "US", "VC", "VG", "VI",
}


def _geocode_location(location: str) -> dict:
    location = location.strip()
    if not location:
        return {"error": "A city or location name is required."}
    try:
        resp = requests.get(
            "https://geocoding-api.open-meteo.com/v1/search",
            params={"name": location, "count": 1, "language": "en", "format": "json"},
            timeout=10,
        )
        resp.raise_for_status()
        data = resp.json()
        results = data.get("results") or []
        if not results:
            return {"error": f"No location found for '{location}'."}
        result = results[0]
        name_parts = [
            result.get("name"),
            result.get("admin1"),
            result.get("country"),
        ]
        return {
            "location": ", ".join(dict.fromkeys(part for part in name_parts if part)),
            "latitude": result["latitude"],
            "longitude": result["longitude"],
            "country_code": result.get("country_code"),
            "timezone": result.get("timezone"),
        }
    except Exception as exc:
        return {"error": f"Location lookup failed: {exc}"}


@tool
def get_location(location: str) -> dict:
    """Find the coordinates of a city, town, or other named location.

    Args:
        location: Place name, optionally followed by its region or country.
    """
    return _geocode_location(location)


def _get_weather_at_coordinates(
    latitude: float,
    longitude: float,
    temperature_unit: str = "celsius",
) -> dict:
    if not -90 <= latitude <= 90 or not -180 <= longitude <= 180:
        return {"error": "Latitude must be between -90 and 90 and longitude between -180 and 180."}
    try:
        resp = requests.get(
            "https://api.open-meteo.com/v1/forecast",
            params={
                "latitude": latitude,
                "longitude": longitude,
                "current": (
                    "temperature_2m,relative_humidity_2m,apparent_temperature,"
                    "is_day,precipitation,weather_code,wind_speed_10m"
                ),
                "timezone": "auto",
                "temperature_unit": temperature_unit,
            },
            timeout=10,
        )
        resp.raise_for_status()
        data = resp.json()
        current = data.get("current")
        if not current:
            return {"error": "Weather service returned no current conditions."}
        temperature = current.get("temperature_2m")
        if temperature is None:
            return {"error": "Weather service returned no current temperature."}
        current_units = data.get("current_units", {})
        temperature_symbol = current_units.get(
            "temperature_2m",
            "°F" if temperature_unit == "fahrenheit" else "°C",
        ) or ("°F" if temperature_unit == "fahrenheit" else "°C")
        weather_code = current.get("weather_code")
        feels_like = current.get("apparent_temperature")
        return {
            "latitude": latitude,
            "longitude": longitude,
            "temperature": f"{temperature} {temperature_symbol}",
            "temperature_value": temperature,
            "temperature_unit": temperature_symbol,
            "feels_like": (
                f"{feels_like} {temperature_symbol}" if feels_like is not None else None
            ),
            "humidity": current.get("relative_humidity_2m"),
            "precipitation": current.get("precipitation"),
            "weather_code": weather_code,
            "conditions": WEATHER_CODE_DESCRIPTIONS.get(weather_code, "Unknown"),
            "windspeed": current.get("wind_speed_10m"),
            "wind_speed_unit": current_units.get("wind_speed_10m", "km/h"),
            "time": current.get("time"),
            "source": "Open-Meteo",
        }
    except Exception as exc:
        return {"error": f"Weather lookup failed: {exc}"}


@tool
def get_weather(latitude: float, longitude: float) -> dict:
    """Get current weather for coordinates using Open-Meteo.

    For a named city or place, use get_weather_for_location instead.

    Args:
        latitude: Latitude of the location.
        longitude: Longitude of the location.
    """
    return _get_weather_at_coordinates(latitude, longitude)


def _get_weather_for_location(location: str) -> dict:
    resolved = _geocode_location(location)
    if "error" in resolved:
        return resolved
    temperature_unit = (
        "fahrenheit"
        if resolved.get("country_code") in FAHRENHEIT_COUNTRY_CODES
        else "celsius"
    )
    weather = _get_weather_at_coordinates(
        resolved["latitude"],
        resolved["longitude"],
        temperature_unit,
    )
    if "error" in weather:
        return weather
    return {"location": resolved["location"], **weather}


@tool
def get_weather_for_location(location: str) -> dict:
    """Look up current weather for a named city, town, or location.

    Args:
        location: Place name, optionally followed by its region or country.
    """
    return _get_weather_for_location(location)


_SAFE_MATH = {
    "sin": math.sin, "cos": math.cos, "tan": math.tan,
    "sqrt": math.sqrt, "log": math.log, "log10": math.log10,
    "exp": math.exp, "pi": math.pi, "e": math.e,
}
_SAFE_OPS = (ast.Add, ast.Sub, ast.Mult, ast.Div, ast.Pow, ast.Mod, ast.FloorDiv, ast.USub, ast.UAdd)


def _eval_node(node):
    if isinstance(node, ast.Expression):
        return _eval_node(node.body)
    if isinstance(node, ast.Constant):
        if isinstance(node.value, (int, float)) and not isinstance(node.value, bool):
            return node.value
        raise ValueError("Unsupported constant")
    if isinstance(node, ast.BinOp):
        if type(node.op) not in _SAFE_OPS:
            raise ValueError("Unsupported operator")
        left = _eval_node(node.left)
        right = _eval_node(node.right)
        if isinstance(node.op, ast.Add):
            return left + right
        if isinstance(node.op, ast.Sub):
            return left - right
        if isinstance(node.op, ast.Mult):
            return left * right
        if isinstance(node.op, ast.Div):
            return left / right
        if isinstance(node.op, ast.Pow):
            return left ** right
        if isinstance(node.op, ast.Mod):
            return left % right
        if isinstance(node.op, ast.FloorDiv):
            return left // right
    if isinstance(node, ast.UnaryOp):
        if type(node.op) not in (ast.USub, ast.UAdd):
            raise ValueError("Unsupported operator")
        val = _eval_node(node.operand)
        return -val if isinstance(node.op, ast.USub) else val
    if isinstance(node, ast.Call):
        if not isinstance(node.func, ast.Name) or node.func.id not in _SAFE_MATH:
            raise ValueError("Unsupported function")
        args = [_eval_node(a) for a in node.args]
        if node.keywords:
            raise ValueError("Unsupported keyword")
        return _SAFE_MATH[node.func.id](*args)
    raise ValueError("Unsupported expression")


@tool
def calculate(expression: str) -> dict:
    """Evaluate a mathematical expression safely.

    Args:
        expression: A math expression using +,-,*,/,**,%,// and math functions.
    """
    try:
        tree = ast.parse(expression, mode="eval")
        result = _eval_node(tree)
        return {"result": result}
    except Exception as exc:
        return {"error": str(exc)}


_LENGTH = {
    "m": 1.0, "km": 1000.0, "cm": 0.01, "mm": 0.001,
    "mile": 1609.344, "yard": 0.9144, "foot": 0.3048, "inch": 0.0254,
}
_WEIGHT = {"kg": 1.0, "g": 0.001, "lb": 0.45359237, "oz": 0.028349523125}


@tool
def convert_unit(value: float, from_unit: str, to_unit: str, category: str) -> dict:
    """Convert a value between units within a category.

    Args:
        value: The numeric value.
        from_unit: Source unit.
        to_unit: Target unit.
        category: One of "length", "weight", "temperature".
    """
    category = category.lower()
    fu = from_unit.lower()
    tu = to_unit.lower()
    if category == "length":
        if fu not in _LENGTH or tu not in _LENGTH:
            return {"error": f"Unknown unit for length: {from_unit} or {to_unit}"}
        result = value * _LENGTH[fu] / _LENGTH[tu]
    elif category == "weight":
        if fu not in _WEIGHT or tu not in _WEIGHT:
            return {"error": f"Unknown unit for weight: {from_unit} or {to_unit}"}
        result = value * _WEIGHT[fu] / _WEIGHT[tu]
    elif category == "temperature":
        units = {"celsius", "fahrenheit", "kelvin"}
        if fu not in units or tu not in units:
            return {"error": f"Unknown unit for temperature: {from_unit} or {to_unit}"}
        # to celsius
        if fu == "celsius":
            c = value
        elif fu == "fahrenheit":
            c = (value - 32) * 5 / 9
        else:
            c = value - 273.15
        if tu == "celsius":
            result = c
        elif tu == "fahrenheit":
            result = c * 9 / 5 + 32
        else:
            result = c + 273.15
    else:
        return {"error": f"Unknown category: {category}"}
    return {"value": value, "from": from_unit, "to": to_unit, "result": result, "category": category}


@tool
def get_current_time(timezone: str = "UTC") -> dict:
    """Get the current date/time in a given timezone.

    Args:
        timezone: IANA timezone name, e.g. "UTC", "America/New_York".
    """
    try:
        tz = ZoneInfo(timezone)
    except ZoneInfoNotFoundError:
        return {"error": f"Unknown timezone: {timezone}"}
    now = datetime.now(tz)
    return {"timezone": timezone, "datetime": now.isoformat(), "utc_offset": str(now.utcoffset())}


@tool
def search_wikipedia(query: str) -> dict:
    """Search Wikipedia for a summary of a topic.

    Args:
        query: The topic to look up.
    """
    try:
        from urllib.parse import quote
        url = f"https://en.wikipedia.org/api/rest_v1/page/summary/{quote(query)}"
        resp = requests.get(url, timeout=10)
        if resp.status_code == 404:
            return {"error": f"No Wikipedia article found for {query}"}
        resp.raise_for_status()
        data = resp.json()
        return {
            "title": data.get("title"),
            "extract": data.get("extract"),
            "url": (data.get("content_urls") or {}).get("desktop", {}).get("page"),
        }
    except Exception as exc:
        return {"error": str(exc)}


def build_graph(model: BaseChatModel, retriever: SimpleRAGRetriever | None = None, tools: list | None = None):
    """Compile search -> retrieve -> chatbot so each reply can use fresh web results and documents."""

    if tools:
        model = model.bind_tools(tools)

    def search(state: State):
        query = _latest_user_text(state["messages"])
        return {"search_results": search_web(query)}

    def retrieve(state: State):
        if retriever is None:
            return {"documents": []}
        query = _latest_user_text(state["messages"])
        results = retriever.retrieve(query)
        documents = [f"[{meta.get('source', 'doc')}] {content}" for content, meta in results]
        return {"documents": documents}

    def chatbot(state: State):
        results = state.get("search_results") or "No web results found."
        documents = state.get("documents") or []
        doc_text = "\n".join(documents) if documents else "No document results found."
        prompt = f"{SYSTEM_PROMPT}\n\nWeb search results:\n{results}\n\nDocument results:\n{doc_text}"
        reply = model.invoke([SystemMessage(prompt), *state["messages"]])
        return {"messages": [reply]}

    def should_continue(state: State):
        messages = state["messages"]
        last_message = messages[-1]
        if isinstance(last_message, AIMessage) and getattr(last_message, "tool_calls", None):
            return "tools"
        return END

    tool_node = ToolNode(tools or [])

    graph = StateGraph(State)
    graph.add_node("search", search)
    graph.add_node("retrieve", retrieve)
    graph.add_node("chatbot", chatbot)
    graph.add_node("tools", tool_node)
    graph.add_edge(START, "search")
    graph.add_edge(START, "retrieve")
    graph.add_edge("search", "chatbot")
    graph.add_edge("retrieve", "chatbot")
    graph.add_conditional_edges("chatbot", should_continue, {"tools": "tools", END: END})
    graph.add_edge("tools", "chatbot")
    return graph.compile(checkpointer=MemorySaver())


def _latest_reply(messages) -> str:
    for message in reversed(messages):
        if isinstance(message, AIMessage):
            content = message.content
            if isinstance(content, str):
                return content
            # Some models return a list of content blocks.
            return "".join(
                block.get("text", "") if isinstance(block, dict) else str(block)
                for block in content
            )
    return ""


def _format_sources(search_results: str, documents: list[str]) -> list[str]:
    sources = []
    for result in search_results.split("\n\n"):
        lines = result.splitlines()
        if len(lines) >= 2 and lines[1].startswith(("http://", "https://")):
            title = re.sub(r"^\d+\.\s*", "", lines[0]).strip()
            sources.append(f"{title}: {lines[1]}")

    for document in documents:
        if document.startswith("[") and "]" in document:
            source = document[1 : document.index("]")]
            if source and source not in sources:
                sources.append(source)
    return sources


def _format_weather_result(result: dict) -> str | None:
    if result.get("error") or not result.get("temperature"):
        return None
    location = result.get("location") or (
        f"coordinates {result.get('latitude')}, {result.get('longitude')}"
    )
    conditions = result.get("conditions", "Conditions unavailable")
    lines = [
        f"Current weather in {location}: {conditions}.",
        f"Temperature: {result['temperature']}.",
    ]
    if result.get("feels_like"):
        lines.append(f"Feels like: {result['feels_like']}.")
    if result.get("humidity") is not None:
        lines.append(f"Humidity: {result['humidity']}%.")
    if result.get("windspeed") is not None:
        lines.append(
            f"Wind: {result['windspeed']} {result.get('wind_speed_unit', 'km/h')}."
        )
    if result.get("time"):
        lines.append(f"Local time: {result['time']}.")
    return " ".join(lines) + "\n\nSources:\n- Open-Meteo"


def _format_weather_reply(messages: list[BaseMessage]) -> str | None:
    latest_user_index = max(
        (index for index, message in enumerate(messages) if isinstance(message, HumanMessage)),
        default=-1,
    )
    for message in reversed(messages[latest_user_index + 1 :]):
        if not isinstance(message, ToolMessage) or message.name not in {
            "get_weather",
            "get_weather_for_location",
        }:
            continue
        result = message.content
        if isinstance(result, str):
            try:
                result = json.loads(result)
            except json.JSONDecodeError:
                return None
        if isinstance(result, dict):
            return _format_weather_result(result)
        return None
    return None


def _is_weather_query(text: str) -> bool:
    return bool(re.search(r"\b(weather|temperature|forecast|rain|snow)\b", text, re.IGNORECASE))


def _extract_weather_location(text: str) -> str | None:
    matches = list(re.finditer(r"\b(?:in|at)\s+(.+)", text, re.IGNORECASE))
    if matches:
        location = matches[-1].group(1)
    else:
        match = re.search(
            r"\bfor\s+(?!the\s+(?:next|following)\b)(.+)",
            text,
            re.IGNORECASE,
        )
        if not match:
            return None
        location = match.group(1)

    location = re.split(r"[?.!;]", location, maxsplit=1)[0].strip()
    location = re.sub(
        r"\s+(?:for\s+)?(?:right now|currently|today|tonight|tomorrow|please)$",
        "",
        location,
        flags=re.IGNORECASE,
    )
    return location or None


def chat_turn(graph, text: str, thread_id: str) -> str:
    """Send one user message and return the assistant's reply text."""
    result = graph.invoke(
        {"messages": [HumanMessage(text)]},
        {"configurable": {"thread_id": thread_id}},
    )
    messages = result["messages"]
    reply = _format_weather_reply(messages)
    if reply is None and _is_weather_query(text):
        location = _extract_weather_location(text)
        if location:
            weather = _get_weather_for_location(location)
            reply = _format_weather_result(weather)
            if reply is None:
                reply = f"Current weather lookup failed: {weather.get('error', 'no current data returned')}."
        else:
            reply = "Which location should I check for the current weather?"
    if reply is None:
        reply = _latest_reply(messages)
        sources = _format_sources(
            result.get("search_results", ""),
            result.get("documents", []),
        )
        if sources:
            reply = f"{reply}\n\nSources:\n" + "\n".join(f"- {source}" for source in sources)
    return reply


def load_voice_model(model_name: str | None = None) -> str:
    from speech_to_text import DEFAULT_MODEL, resolve_model_path

    model_name = model_name or os.environ.get("WHISPER_MODEL") or DEFAULT_MODEL
    return resolve_model_path(model_name)


def listen_for_prompt(model: str) -> str:
    from speech_to_text import transcribe_once
    return transcribe_once(model)


def create_speech_engine():
    """Create an offline text-to-speech engine when speech output is enabled."""
    if sys.platform == "darwin":
        return None

    import pyttsx3

    return pyttsx3.init()


def speak_text(engine, text: str) -> None:
    if sys.platform == "darwin":
        process = subprocess.Popen(["say", text])
        try:
            process.wait()
        except KeyboardInterrupt:
            if process.poll() is None:
                process.terminate()
                process.wait()
        return

    engine.say(text)
    try:
        engine.runAndWait()
    except KeyboardInterrupt:
        engine.stop()


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Run the Fluffy terminal chatbot.")
    parser.add_argument(
        "--speak",
        action="store_true",
        help="Read chatbot replies aloud using the system voice",
    )
    parser.add_argument(
        "--voice",
        action="store_true",
        help="Capture user prompts from the microphone using local Whisper speech recognition",
    )
    parser.add_argument(
        "--voice-model",
        default=os.environ.get("WHISPER_MODEL"),
        help="Local MLX Whisper model directory; model files are never downloaded",
    )
    args = parser.parse_args(argv)

    load_dotenv()
    token = os.environ.get("HF_TOKEN")
    if not token:
        print(
            "Set HF_TOKEN to a Hugging Face token with Inference Providers access.",
            file=sys.stderr,
        )
        raise SystemExit(1)

    model_name = os.environ.get("HF_MODEL", DEFAULT_MODEL)
    print(f"Using model: {model_name}")

    retriever = None
    if os.path.isdir(DOCS_DIR):
        docs = load_documents(DOCS_DIR)
        if docs:
            retriever = SimpleRAGRetriever(docs)
    all_tools = [
        get_exchange_rate,
        convert_currency,
        get_weather,
        get_weather_for_location,
        get_location,
        calculate,
        convert_unit,
        get_current_time,
        search_wikipedia,
    ]
    #all_tools = [get_exchange_rate, convert_currency, get_weather, calculate, convert_unit, get_current_time]
    graph = build_graph(
        ChatOpenAI(
            model=model_name,
            api_key=token,
            base_url=HF_ROUTER,
            temperature=0.7,
        ),
        retriever=retriever,
        tools=all_tools,
    )
    thread_id = "cli"
    voice_model = load_voice_model(args.voice_model) if args.voice else None
    speech_engine = create_speech_engine() if args.speak else None

    input_mode = "Speak a message" if args.voice else "Type a message"
    print(f"LangGraph chatbot. {input_mode}, or say/type 'quit' to exit.")
    while True:
        try:
            if args.voice:
                text = listen_for_prompt(voice_model).strip()
            else:
                text = input("You: ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break
        if not text:
            continue
        if text.lower() in {"quit", "exit"}:
            break
        #print("Searching the web...")
        reply = chat_turn(graph, text, thread_id)
        print(f"Bot: {reply}")
        spoken_reply = reply.partition("\n\nSources:\n")[0]
        if args.speak and spoken_reply:
            speak_text(speech_engine, spoken_reply)


if __name__ == "__main__":
    main()
