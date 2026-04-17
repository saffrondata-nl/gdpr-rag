import sys
from pathlib import Path
from unittest.mock import MagicMock

import pytest
from langchain_core.documents import Document

ROOT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT_DIR))


@pytest.fixture
def sample_documents():
    """Realistic GDPR-style chunks for testing."""
    return [
        Document(
            page_content="Article 4 Definitions For the purposes of this Regulation: "
            "(1) 'personal data' means any information relating to an "
            "identified or identifiable natural person.",
            metadata={"source": "test.pdf", "page": 33},
        ),
        Document(
            page_content="Article 5 Principles relating to processing of personal data "
            "1. Personal data shall be processed lawfully, fairly and in "
            "a transparent manner.",
            metadata={"source": "test.pdf", "page": 35},
        ),
        Document(
            page_content="Recital 26 The principles of data protection should apply to "
            "any information concerning an identified or identifiable natural person.",
            metadata={"source": "test.pdf", "page": 10},
        ),
    ]


@pytest.fixture
def mock_vector_store(sample_documents):
    """Mocked ChromaDB that returns predictable results."""
    mock_vs = MagicMock()
    mock_vs.similarity_search.return_value = sample_documents
    return mock_vs
