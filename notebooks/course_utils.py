"""Shared helpers for the notebooks: model loading, public datasets, and two reusable tools."""
import os
from functools import lru_cache

import pandas as pd
import requests
from dotenv import find_dotenv, load_dotenv
from langchain.chat_models import init_chat_model
from langchain.embeddings import init_embeddings
from langchain_core.tools import tool

load_dotenv(find_dotenv())

HEADERS = {"User-Agent": "understanding-agents-course/0.1 (learning project)"}
SEABORN_DATA = "https://raw.githubusercontent.com/mwaskom/seaborn-data/master"


def get_llm(temperature: float = 0.0):
    """Chat model chosen by the MODEL env var (default: openai:gpt-4o-mini)."""
    return init_chat_model(os.getenv("MODEL", "openai:gpt-4o-mini"), temperature=temperature)


def get_embeddings():
    """Embedding model chosen by EMBEDDING_MODEL (default: openai:text-embedding-3-small)."""
    return init_embeddings(os.getenv("EMBEDDING_MODEL", "openai:text-embedding-3-small"))


@lru_cache(maxsize=None)
def load_titanic() -> pd.DataFrame:
    """Titanic passengers (891 rows). Source: seaborn-data."""
    return pd.read_csv(f"{SEABORN_DATA}/titanic.csv")


@lru_cache(maxsize=None)
def load_tips() -> pd.DataFrame:
    """Restaurant bills and tips (244 rows). Source: seaborn-data."""
    return pd.read_csv(f"{SEABORN_DATA}/tips.csv")


def load_reviews(n: int = 40, offset: int = 0) -> list[dict]:
    """Rotten Tomatoes movie-review snippets with labels 'neg'/'pos' (Hugging Face datasets-server)."""
    resp = requests.get(
        "https://datasets-server.huggingface.co/rows",
        params={"dataset": "cornell-movie-review-data/rotten_tomatoes", "config": "default",
                "split": "train", "offset": offset, "length": min(n, 100)},
        headers=HEADERS, timeout=30,
    )
    resp.raise_for_status()
    return [{"text": r["row"]["text"], "label": "pos" if r["row"]["label"] == 1 else "neg"}
            for r in resp.json()["rows"]]


def wikipedia_page_text(title: str) -> str:
    """Plain-text body of a Wikipedia article."""
    resp = requests.get(
        "https://en.wikipedia.org/w/api.php",
        params={"action": "query", "prop": "extracts", "explaintext": 1, "titles": title,
                "redirects": 1, "format": "json"},
        headers=HEADERS, timeout=30,
    )
    resp.raise_for_status()
    page = next(iter(resp.json()["query"]["pages"].values()))
    return page.get("extract", "")


@tool
def get_weather(city: str) -> str:
    """Get a 3-day weather forecast (max/min temperature in C, rainfall in mm) for a city."""
    geo = requests.get("https://geocoding-api.open-meteo.com/v1/search",
                       params={"name": city, "count": 1}, timeout=15).json()
    if not geo.get("results"):
        return f"Could not find a place called {city!r}."
    place = geo["results"][0]
    daily = requests.get(
        "https://api.open-meteo.com/v1/forecast",
        params={"latitude": place["latitude"], "longitude": place["longitude"],
                "daily": "temperature_2m_max,temperature_2m_min,precipitation_sum",
                "forecast_days": 3, "timezone": "auto"},
        timeout=15,
    ).json()["daily"]
    lines = [f"{d}: {hi}C / {lo}C, rain {rain} mm"
             for d, hi, lo, rain in zip(daily["time"], daily["temperature_2m_max"],
                                        daily["temperature_2m_min"], daily["precipitation_sum"])]
    return f"Forecast for {place['name']}, {place.get('country', '')}:\n" + "\n".join(lines)


@tool
def wikipedia_summary(topic: str) -> str:
    """Look up a topic on Wikipedia and return the summary of the best-matching article."""
    search = requests.get(
        "https://en.wikipedia.org/w/api.php",
        params={"action": "query", "list": "search", "srsearch": topic, "srlimit": 1, "format": "json"},
        headers=HEADERS, timeout=15,
    ).json()["query"]["search"]
    if not search:
        return f"No Wikipedia article found for {topic!r}."
    title = search[0]["title"]
    summary = requests.get(
        f"https://en.wikipedia.org/api/rest_v1/page/summary/{title.replace(' ', '_')}",
        headers=HEADERS, timeout=15,
    ).json()
    return f"{title}: {summary.get('extract', 'No summary available.')}"
