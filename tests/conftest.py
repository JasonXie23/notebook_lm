import pytest
import numpy as np
from unittest.mock import MagicMock

from src.document_processing.doc_processor import DocumentChunk
from src.embeddings.embedding_generator import EmbeddedChunk


@pytest.fixture
def sample_chunk():
    return DocumentChunk(
        content="This is a sample text chunk for testing purposes.",
        source_file="test_document.pdf",
        source_type="pdf",
        page_number=1,
        chunk_index=0,
        start_char=0,
        end_char=48,
        metadata={"total_pages": 10},
    )


@pytest.fixture
def sample_chunks():
    return [
        DocumentChunk(
            content=f"Content of chunk number {i}.",
            source_file="test_document.pdf",
            source_type="pdf",
            page_number=i + 1,
            chunk_index=i,
            start_char=i * 100,
            end_char=(i + 1) * 100 - 1,
            metadata={"total_pages": 5},
        )
        for i in range(5)
    ]


@pytest.fixture
def sample_embedding():
    return np.random.rand(384).astype(np.float32)


@pytest.fixture
def sample_embedded_chunk(sample_chunk, sample_embedding):
    return EmbeddedChunk(
        chunk=sample_chunk,
        embedding=sample_embedding,
        embedding_model="BAAI/bge-small-en-v1.5",
    )


@pytest.fixture
def mock_search_results():
    return [
        {
            "id": "pdf_0_abc12345",
            "score": 0.92,
            "content": "Relevant content from document.",
            "citation": {
                "source_file": "test.pdf",
                "source_type": "pdf",
                "page_number": 1,
                "chunk_index": 0,
                "start_char": 0,
                "end_char": 100,
            },
            "metadata": {"total_pages": 10},
            "embedding_model": "BAAI/bge-small-en-v1.5",
        },
        {
            "id": "pdf_1_def67890",
            "score": 0.85,
            "content": "More relevant content from another part.",
            "citation": {
                "source_file": "test.pdf",
                "source_type": "pdf",
                "page_number": 2,
                "chunk_index": 1,
                "start_char": 100,
                "end_char": 200,
            },
            "metadata": {"total_pages": 10},
            "embedding_model": "BAAI/bge-small-en-v1.5",
        },
    ]
