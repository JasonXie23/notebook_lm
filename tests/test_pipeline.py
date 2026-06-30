"""Integration tests for the end-to-end RAG pipeline."""
import json
import pytest
import numpy as np
from unittest.mock import MagicMock, patch, call

from src.document_processing.doc_processor import DocumentProcessor, DocumentChunk
from src.embeddings.embedding_generator import EmbeddingGenerator, EmbeddedChunk
from src.vector_database.milvus_vector_db import MilvusVectorDB
from src.generation.rag import RAGGenerator, RAGResult


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

@pytest.fixture
def sample_text_file(tmp_path):
    content = (
        "Retrieval-Augmented Generation (RAG) is a technique that combines "
        "retrieval and generation. It retrieves relevant documents and uses them "
        "as context for an LLM. This improves factual accuracy and reduces hallucinations. "
        "The system consists of an embedder, a vector database, and a language model. "
    ) * 20
    f = tmp_path / "rag_overview.txt"
    f.write_text(content)
    return f


@pytest.fixture
def doc_processor():
    return DocumentProcessor(chunk_size=300, chunk_overlap=50)


@pytest.fixture
def mock_embedding_model():
    model = MagicMock()
    def fake_embed(texts):
        for _ in texts:
            yield np.random.rand(384).astype(np.float32)
    model.embed.side_effect = fake_embed
    return model


@pytest.fixture
def embedding_generator(mock_embedding_model):
    with patch("src.embeddings.embedding_generator.TextEmbedding", return_value=mock_embedding_model):
        gen = EmbeddingGenerator.__new__(EmbeddingGenerator)
        gen.model_name = "BAAI/bge-small-en-v1.5"
        gen.model = mock_embedding_model
        gen.embedding_dim = 384
    return gen


@pytest.fixture
def mock_milvus_client():
    client = MagicMock()
    client.has_collection.return_value = False
    client.create_schema.return_value = MagicMock()
    return client


@pytest.fixture
def vector_db(mock_milvus_client):
    with patch("src.vector_database.milvus_vector_db.MilvusClient", return_value=mock_milvus_client):
        return MilvusVectorDB(db_path=":memory:", collection_name="pipeline_test", embedding_dim=384)


@pytest.fixture
def mock_openai_client():
    client = MagicMock()
    completion = MagicMock()
    completion.choices[0].message.content = (
        "RAG combines retrieval and generation to improve LLM accuracy [1][2]."
    )
    client.chat.completions.create.return_value = completion
    return client


@pytest.fixture
def rag_generator(embedding_generator, vector_db, mock_openai_client):
    with patch("src.generation.rag.OpenAI", return_value=mock_openai_client):
        return RAGGenerator(
            embedding_generator=embedding_generator,
            vector_db=vector_db,
            openai_api_key="test-key",
            model_name="gpt-4o-mini",
        )


# ---------------------------------------------------------------------------
# Pipeline tests
# ---------------------------------------------------------------------------

class TestDocumentIngestionPipeline:
    """Tests covering document → chunks → embeddings → vector DB insertion."""

    def test_process_and_embed_produces_embedded_chunks(
        self, doc_processor, embedding_generator, sample_text_file, mock_embedding_model
    ):
        chunks = doc_processor.process_document(str(sample_text_file))
        assert len(chunks) > 0

        def fake_embed(texts):
            for _ in texts:
                yield np.random.rand(384).astype(np.float32)
        mock_embedding_model.embed.side_effect = fake_embed

        embedded = embedding_generator.generate_embeddings(chunks)
        assert len(embedded) == len(chunks)
        assert all(isinstance(e, EmbeddedChunk) for e in embedded)

    def test_insert_into_vector_db(
        self, doc_processor, embedding_generator, vector_db, sample_text_file, mock_embedding_model
    ):
        chunks = doc_processor.process_document(str(sample_text_file))

        def fake_embed(texts):
            for _ in texts:
                yield np.random.rand(384).astype(np.float32)
        mock_embedding_model.embed.side_effect = fake_embed

        embedded = embedding_generator.generate_embeddings(chunks)
        vector_db.client.insert.return_value = MagicMock()

        ids = vector_db.insert_embeddings(embedded)
        assert len(ids) == len(embedded)
        vector_db.client.insert.assert_called_once()

    def test_chunk_ids_are_unique(self, doc_processor, sample_text_file):
        chunks = doc_processor.process_document(str(sample_text_file))
        ids = [c.chunk_id for c in chunks]
        assert len(ids) == len(set(ids))

    def test_embedded_chunks_vector_db_format_valid(
        self, doc_processor, embedding_generator, sample_text_file, mock_embedding_model
    ):
        chunks = doc_processor.process_document(str(sample_text_file))

        def fake_embed(texts):
            for _ in texts:
                yield np.random.rand(384).astype(np.float32)
        mock_embedding_model.embed.side_effect = fake_embed

        embedded = embedding_generator.generate_embeddings(chunks)
        for ec in embedded:
            fmt = ec.to_vector_db_format()
            assert isinstance(fmt["vector"], list)
            assert len(fmt["vector"]) == 384
            assert fmt["source_type"] == "txt"


class TestRetrievalGenerationPipeline:
    """Tests covering query → retrieval → generation."""

    def _make_search_results(self, n=3):
        return [
            {
                "id": f"chunk_{i}",
                "score": 0.9 - i * 0.05,
                "content": f"Content about RAG topic number {i}.",
                "citation": {
                    "source_file": "rag_overview.txt",
                    "source_type": "txt",
                    "page_number": None,
                    "chunk_index": i,
                    "start_char": i * 100,
                    "end_char": (i + 1) * 100,
                },
                "metadata": {},
                "embedding_model": "BAAI/bge-small-en-v1.5",
            }
            for i in range(n)
        ]

    def test_full_rag_query_returns_result(self, rag_generator, vector_db, mock_embedding_model):
        def fake_embed(texts):
            for _ in texts:
                yield np.random.rand(384).astype(np.float32)
        mock_embedding_model.embed.side_effect = fake_embed
        vector_db.client.search.return_value = [
            [
                {
                    "id": r["id"],
                    "distance": r["score"],
                    "entity": {
                        "content": r["content"],
                        "source_file": r["citation"]["source_file"],
                        "source_type": r["citation"]["source_type"],
                        "page_number": r["citation"]["page_number"] or -1,
                        "chunk_index": r["citation"]["chunk_index"],
                        "start_char": r["citation"]["start_char"] or -1,
                        "end_char": r["citation"]["end_char"] or -1,
                        "metadata": r["metadata"],
                        "embedding_model": r["embedding_model"],
                    },
                }
                for r in self._make_search_results(3)
            ]
        ]
        result = rag_generator.generate_response("What is RAG?")
        assert isinstance(result, RAGResult)
        assert result.response
        assert result.retrieval_count > 0
        assert len(result.sources_used) > 0

    def test_rag_result_has_citation_references(self, rag_generator, vector_db, mock_embedding_model):
        def fake_embed(texts):
            for _ in texts:
                yield np.random.rand(384).astype(np.float32)
        mock_embedding_model.embed.side_effect = fake_embed
        vector_db.client.search.return_value = [
            [
                {
                    "id": r["id"],
                    "distance": r["score"],
                    "entity": {
                        "content": r["content"],
                        "source_file": r["citation"]["source_file"],
                        "source_type": r["citation"]["source_type"],
                        "page_number": -1,
                        "chunk_index": r["citation"]["chunk_index"],
                        "start_char": -1,
                        "end_char": -1,
                        "metadata": {},
                        "embedding_model": "BAAI/bge-small-en-v1.5",
                    },
                }
                for r in self._make_search_results(2)
            ]
        ]
        result = rag_generator.generate_response("Explain retrieval augmented generation.")
        citation_summary = result.get_citation_summary()
        assert "rag_overview.txt" in citation_summary

    def test_pipeline_empty_query_short_circuits(self, rag_generator):
        result = rag_generator.generate_response("  ")
        assert "valid question" in result.response.lower()
        assert result.retrieval_count == 0
        assert result.sources_used == []

    def test_pipeline_no_documents_returns_helpful_message(self, rag_generator, vector_db, mock_embedding_model):
        def fake_embed(texts):
            for _ in texts:
                yield np.random.rand(384).astype(np.float32)
        mock_embedding_model.embed.side_effect = fake_embed
        vector_db.client.search.return_value = [[]]
        result = rag_generator.generate_response("What is the answer?")
        assert result.retrieval_count == 0
        assert "couldn't find" in result.response.lower()


class TestBatchIngestionPipeline:
    """Tests covering batch processing of multiple documents."""

    def test_batch_process_multiple_files(self, doc_processor, tmp_path):
        files = []
        for i in range(3):
            f = tmp_path / f"doc{i}.txt"
            f.write_text(f"Document {i}: " + "Content here. " * 30)
            files.append(str(f))

        all_chunks = doc_processor.batch_process(files)
        assert len(all_chunks) > 0
        source_files = set(c.source_file for c in all_chunks)
        assert len(source_files) == 3

    def test_batch_process_continues_on_failure(self, doc_processor, tmp_path):
        valid = tmp_path / "valid.txt"
        valid.write_text("Valid document content. " * 20)

        all_chunks = doc_processor.batch_process([
            "/does/not/exist.txt",
            str(valid),
            "/also/missing.pdf",
        ])
        assert len(all_chunks) > 0
        assert all(c.source_file == "valid.txt" for c in all_chunks)

    def test_batch_embed_and_insert(
        self, doc_processor, embedding_generator, vector_db, tmp_path, mock_embedding_model
    ):
        files = []
        for i in range(2):
            f = tmp_path / f"file{i}.txt"
            f.write_text(f"File {i} content about RAG systems. " * 15)
            files.append(str(f))

        chunks = doc_processor.batch_process(files)

        def fake_embed(texts):
            for _ in texts:
                yield np.random.rand(384).astype(np.float32)
        mock_embedding_model.embed.side_effect = fake_embed

        embedded = embedding_generator.generate_embeddings(chunks)
        vector_db.client.insert.return_value = MagicMock()

        ids = vector_db.insert_embeddings(embedded)
        assert len(ids) == len(embedded)
