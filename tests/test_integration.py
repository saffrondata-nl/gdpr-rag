import os

import pytest

from gdpr.engine import RAGEngine

# Skip if no API key (for CI/CD)
pytestmark = pytest.mark.skipif(not os.environ.get("GROQ_API_KEY"), reason="GROQ_API_KEY not set")


class TestRAGQuality:
    """
    Evaluation harness for RAG output quality
    """

    @pytest.fixture(scope="class")
    def engine(self):
        """Create engine with real DB for integration testing."""
        engine = RAGEngine(persist_dir="./chroma_db_gdpr")
        if not engine.vector_store:
            pytest.skip("Database not available for integration test")
        return engine

    # Define test cases: (question, expected_keywords)
    EVAL_CASES = [
        (
            "What is the definition of personal data?",
            ["information", "identified", "identifiable", "natural person"],
        ),
        ("What are the principles of data processing?", ["lawfully", "fairly", "transparent"]),
        ("What is the right to erasure?", ["erasure", "controller", "without undue delay"]),
    ]

    @pytest.mark.parametrize("question,expected_keywords", EVAL_CASES)
    def test_answer_contains_expected_keywords(self, engine, question, expected_keywords):
        """Answer should contain key terms from the source text"""
        response = engine.query(question)

        response_lower = response.lower()
        matched = [kw for kw in expected_keywords if kw.lower() in response_lower]

        # At least 50% of keywords should appear
        assert len(matched) >= len(expected_keywords) * 0.5, (
            f"Answer missing expected keywords.\n"
            f"Question: {question}\n"
            f"Expected: {expected_keywords}\n"
            f"Found: {matched}\n"
            f"Response: {response[:200]}..."
        )

    @pytest.mark.parametrize("question,expected_keywords", EVAL_CASES)
    def test_answer_is_not_refusal(self, engine, question, expected_keywords):
        """LLM should always be able to find an answer"""
        response = engine.query(question)

        assert "cannot find" not in response.lower(), (
            f"LLM refused to answer a valid question.\nQuestion: {question}\nResponse: {response}"
        )
