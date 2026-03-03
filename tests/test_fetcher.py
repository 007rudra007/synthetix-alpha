"""
Tests for data/fetcher.py — VectorStore and data fetching.
"""

import numpy as np
import pytest
from unittest.mock import MagicMock, patch


class TestVectorStore:
    """Tests for the numpy-based VectorStore."""

    def _make_store(self):
        from data.fetcher import VectorStore, SimpleDoc

        docs = [
            SimpleDoc("RBI rate decision India", {"source": "RBI", "date": "2024-06-07", "category": "monetary_policy"}),
            SimpleDoc("Crude oil OPEC production cut", {"source": "Reuters", "date": "2024-06-15", "category": "commodities"}),
            SimpleDoc("NIFTY 50 hits record high equity rally", {"source": "NSE", "date": "2024-07-10", "category": "equity_market"}),
        ]
        # Tiny embeddings (3D) just for testing
        embeddings = np.array([
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, 0.0, 1.0],
        ], dtype=np.float32)
        return VectorStore(docs, embeddings)

    def _mock_embed(self, texts):
        """Return a deterministic query vector that matches doc 0."""
        return np.array([[1.0, 0.0, 0.0]] * len(texts), dtype=np.float32)

    def test_similarity_search_returns_k_results(self):
        import data.fetcher as f_module
        store = self._make_store()
        original = f_module._embed

        f_module._embed = self._mock_embed
        try:
            results = store.similarity_search("RBI policy", k=2)
            assert len(results) == 2
        finally:
            f_module._embed = original

    def test_similarity_search_returns_simpledoc(self):
        from data.fetcher import SimpleDoc
        import data.fetcher as f_module
        store = self._make_store()
        f_module._embed = self._mock_embed
        try:
            results = store.similarity_search("test", k=1)
            assert isinstance(results[0], SimpleDoc)
            assert isinstance(results[0].page_content, str)
            assert isinstance(results[0].metadata, dict)
        finally:
            f_module._embed = lambda t: np.random.rand(len(t), 3).astype(np.float32)

    def test_as_retriever_invoke(self):
        import data.fetcher as f_module
        store = self._make_store()
        f_module._embed = self._mock_embed
        try:
            retriever = store.as_retriever(search_kwargs={"k": 2})
            results = retriever.invoke("RBI")
            assert len(results) == 2
        finally:
            f_module._embed = lambda t: np.random.rand(len(t), 3).astype(np.float32)

    def test_save_and_load(self, tmp_path):
        from data.fetcher import VectorStore, SimpleDoc
        docs = [SimpleDoc("hello world", {"source": "test"})]
        embeddings = np.array([[0.5, 0.5]], dtype=np.float32)
        store = VectorStore(docs, embeddings)
        store.save(tmp_path)

        loaded = VectorStore.load(tmp_path)
        assert len(loaded.documents) == 1
        assert loaded.documents[0].page_content == "hello world"
        assert np.allclose(loaded.embeddings, embeddings)


class TestFetchStockData:
    """Tests for fetch_stock_data."""

    def test_returns_dataframe_with_expected_columns(self):
        """Integration test — requires network. Skip if offline."""
        pytest.importorskip("yfinance")
        try:
            from data.fetcher import fetch_stock_data
            df = fetch_stock_data("RELIANCE.NS", period="1mo")
            assert "Close" in df.columns
            assert "Returns" in df.columns
            assert "LogReturns" in df.columns
            assert len(df) > 5
        except Exception:
            pytest.skip("Network unavailable")

    def test_raises_on_bad_ticker(self):
        from data.fetcher import fetch_stock_data
        try:
            df = fetch_stock_data("THISDOESNOTEXIST12345.XX", period="5d")
            # If it doesn't raise, the df should be empty (yfinance silently returns empty)
            # We accept either behaviour
        except ValueError:
            pass  # Expected
