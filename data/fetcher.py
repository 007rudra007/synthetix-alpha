"""
Data fetcher module — stock data via yfinance, news vector search via numpy.
Uses a simple in-memory cosine similarity search (no external vector DB needed).
"""

import json
import os
import pickle
from pathlib import Path

import numpy as np
import pandas as pd
import yfinance as yf
from dotenv import load_dotenv

load_dotenv()

DATA_DIR = Path(__file__).parent
CACHE_DIR = DATA_DIR / "cache"
SEED_NEWS_PATH = DATA_DIR / "seed_news.json"


def fetch_stock_data(ticker: str, period: str = "1y") -> pd.DataFrame:
    """
    Download adjusted close prices and compute log returns.

    Args:
        ticker: Yahoo Finance ticker (e.g. "RELIANCE.NS").
        period: Data period string (e.g. "1y", "6mo").

    Returns:
        DataFrame with columns: Date, Close, Returns (log returns).
    """
    raw = yf.download(ticker, period=period, progress=False)
    if raw.empty:
        raise ValueError(f"No data returned for ticker '{ticker}'")

    # Handle multi-level columns from yfinance
    if isinstance(raw.columns, pd.MultiIndex):
        close = raw["Close"].iloc[:, 0]
    else:
        close = raw["Close"]

    df = pd.DataFrame({"Close": close})
    df["Returns"] = df["Close"].pct_change()
    df["LogReturns"] = np.log(df["Close"] / df["Close"].shift(1))
    df.dropna(inplace=True)
    df.index.name = "Date"
    return df


# ─── Embedding & Vector Search ───────────────────────────────

_embed_model = None


def _get_embed_model():
    """Lazy-load sentence-transformers model."""
    global _embed_model
    if _embed_model is None:
        from sentence_transformers import SentenceTransformer
        model_name = os.getenv("EMBEDDING_MODEL", "sentence-transformers/all-MiniLM-L6-v2")
        _embed_model = SentenceTransformer(model_name)
    return _embed_model


def _embed(texts: list[str]) -> np.ndarray:
    """Compute embeddings for a list of texts. Returns (N, dim) array."""
    model = _get_embed_model()
    return model.encode(texts, normalize_embeddings=True)


def _cosine_similarity(query_vec: np.ndarray, doc_vecs: np.ndarray) -> np.ndarray:
    """Cosine similarity between query (1, dim) and documents (N, dim). Already normalised."""
    return doc_vecs @ query_vec.T


class SimpleDoc:
    """Minimal document container."""
    def __init__(self, page_content: str, metadata: dict = None):
        self.page_content = page_content
        self.metadata = metadata or {}


class VectorStore:
    """
    In-memory vector store using numpy cosine similarity.
    For 16 seed documents this is instant and has zero dependencies.
    """

    def __init__(self, documents: list[SimpleDoc], embeddings: np.ndarray):
        self.documents = documents
        self.embeddings = embeddings  # (N, dim), L2-normalised

    def similarity_search(self, query: str, k: int = 5) -> list[SimpleDoc]:
        """Return top-k most similar documents."""
        query_vec = _embed([query])  # (1, dim)
        scores = _cosine_similarity(query_vec, self.embeddings).flatten()
        top_k = np.argsort(scores)[::-1][:k]
        return [self.documents[i] for i in top_k]

    def as_retriever(self, search_kwargs=None):
        """Return a retriever-like wrapper."""
        k = (search_kwargs or {}).get("k", 5)
        return _Retriever(self, k)

    def save(self, path: Path):
        """Persist to disk."""
        path.mkdir(parents=True, exist_ok=True)
        with open(path / "store.pkl", "wb") as f:
            pickle.dump({"docs": self.documents, "embeddings": self.embeddings}, f)

    @classmethod
    def load(cls, path: Path) -> "VectorStore":
        """Load from disk."""
        with open(path / "store.pkl", "rb") as f:
            data = pickle.load(f)
        return cls(data["docs"], data["embeddings"])


class _Retriever:
    """Minimal retriever interface."""
    def __init__(self, store: VectorStore, k: int):
        self.store = store
        self.k = k

    def invoke(self, query: str) -> list[SimpleDoc]:
        return self.store.similarity_search(query, k=self.k)


def get_vectorstore() -> VectorStore:
    """
    Load cached vector store or build from seed_news.json.
    """
    cache_path = CACHE_DIR
    store_file = cache_path / "store.pkl"

    if store_file.exists():
        return VectorStore.load(cache_path)

    # Build from seed news
    return _build_vectorstore(cache_path)


def _build_vectorstore(cache_path: Path) -> VectorStore:
    """Build vector store from seed news and cache it."""
    with open(SEED_NEWS_PATH, "r", encoding="utf-8") as f:
        news_items = json.load(f)

    documents = []
    texts = []
    for item in news_items:
        text = f"{item['title']}\n\n{item['text']}"
        texts.append(text)
        documents.append(SimpleDoc(
            page_content=text,
            metadata={
                "source": item.get("source", "Unknown"),
                "date": item.get("date", ""),
                "category": item.get("category", "general"),
            },
        ))

    embeddings = _embed(texts)
    store = VectorStore(documents, embeddings)
    store.save(cache_path)
    return store


if __name__ == "__main__":
    # Quick test
    print("Fetching RELIANCE.NS data...")
    df = fetch_stock_data("RELIANCE.NS", period="6mo")
    print(df.tail())
    print(f"\n{len(df)} data points loaded.")

    print("\nBuilding vector store from seed news...")
    vs = get_vectorstore()
    results = vs.similarity_search("RBI monetary policy", k=3)
    print(f"Top 3 results for 'RBI monetary policy':")
    for r in results:
        print(f"  - {r.metadata.get('source')}: {r.page_content[:80]}...")
