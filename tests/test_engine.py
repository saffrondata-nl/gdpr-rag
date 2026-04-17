from unittest.mock import MagicMock, patch

import pytest
from langchain_core.language_models import BaseChatModel

from gdpr.engine import RAGEngine


class TestRAGEngineInit:
    """Tests for engine initialization"""

    @patch("gdpr.engine.Chroma")
    @patch("gdpr.engine.HuggingFaceEmbeddings")
    @patch("gdpr.engine.ChatGroq")
    @patch("gdpr.engine.os.path.exists", return_value=True)
    def test_loads_existing_db(self, mock_exists, mock_groq, mock_emb, mock_chroma):
        """Engine should load existing DB on init."""
        mock_store = MagicMock()
        mock_chroma.return_value = mock_store

        engine = RAGEngine(persist_dir="./test_db")

        mock_exists.assert_called_once_with("./test_db")
        mock_chroma.assert_called_once()
        assert engine.vector_store is not None
        assert engine.vector_store == mock_store

    @patch("gdpr.engine.Chroma")
    @patch("gdpr.engine.HuggingFaceEmbeddings")
    @patch("gdpr.engine.ChatGroq")
    @patch("gdpr.engine.os.path.exists", return_value=False)
    def test_no_db_sets_none(self, mock_exists, mock_groq, mock_emb, mock_chroma):
        """Engine should set vector_store to None if no DB exists."""
        engine = RAGEngine(persist_dir="./nonexistent_db")

        mock_exists.assert_called_once_with("./nonexistent_db")
        mock_chroma.assert_not_called()
        assert engine.vector_store is None


class TestRAGEngineQuery:
    @patch("gdpr.engine.Chroma")
    @patch("gdpr.engine.HuggingFaceEmbeddings")
    @patch("gdpr.engine.os.path.exists", return_value=True)
    def test_query_returns_answer(
        self, mock_exists, mock_emb, mock_chroma, mock_vector_store, sample_documents
    ):
        """Query should return a string answer"""
        mock_vector_store.similarity_search.return_value = sample_documents
        mock_chroma.return_value = mock_vector_store

        # 1. Create a Fake LLM that returns a string
        fake_llm = MagicMock(spec=BaseChatModel)
        fake_llm.invoke.return_value = (
            "Personal data means any information relating to an identifiable person."
        )

        # 2. Create Engine with Fake LLM
        engine = RAGEngine(persist_dir="./fake", llm=fake_llm)

        # 3. Mock the chain creation to return a mock chain that returns the string
        mock_chain = MagicMock()
        mock_chain.invoke.return_value = (
            "Personal data means any information relating to an identifiable person."
        )

        with patch.object(engine, "_create_chain", return_value=mock_chain):
            result = engine.query("What is personal data?")

            assert (
                result == "Personal data means any information relating to an identifiable person."
            )
            mock_vector_store.similarity_search.assert_called_once_with(
                "What is personal data?", k=3
            )

    @patch("gdpr.engine.ChatGroq")
    @patch("gdpr.engine.HuggingFaceEmbeddings")
    def test_query_no_results(self, mock_emb, mock_groq):
        """Query should handle empty retrieval gracefully"""
        mock_vs = MagicMock()
        mock_vs.similarity_search.return_value = []

        engine = RAGEngine.__new__(RAGEngine)
        engine.vector_store = mock_vs

        result = engine.query("obscure question")
        assert result == "No relevant documents found."

    def test_query_no_database(self):
        """Query should raise error if no database loaded"""
        engine = RAGEngine.__new__(RAGEngine)
        engine.vector_store = None

        with pytest.raises(RuntimeError, match="No database loaded"):
            engine.query("test")
