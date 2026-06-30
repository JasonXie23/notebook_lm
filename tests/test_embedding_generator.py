"""Tests for EmbeddedChunk and EmbeddingGenerator."""
import pytest
import numpy as np
from unittest.mock import MagicMock, patch

from src.embeddings.embedding_generator import EmbeddedChunk, EmbeddingGenerator
from src.document_processing.doc_processor import DocumentChunk


class TestEmbeddedChunk:
    def test_to_vector_db_format_keys(self, sample_embedded_chunk):
        result = sample_embedded_chunk.to_vector_db_format()
        expected_keys = {
            "id", "vector", "content", "source_file", "source_type",
            "page_number", "chunk_index", "start_char", "end_char",
            "metadata", "embedding_model",
        }
        assert expected_keys.issubset(result.keys())

    def test_to_vector_db_format_vector_is_list(self, sample_embedded_chunk):
        result = sample_embedded_chunk.to_vector_db_format()
        assert isinstance(result["vector"], list)
        assert len(result["vector"]) == 384

    def test_to_vector_db_format_id_matches_chunk_id(self, sample_embedded_chunk):
        result = sample_embedded_chunk.to_vector_db_format()
        assert result["id"] == sample_embedded_chunk.chunk.chunk_id

    def test_to_vector_db_format_content_matches(self, sample_embedded_chunk):
        result = sample_embedded_chunk.to_vector_db_format()
        assert result["content"] == sample_embedded_chunk.chunk.content

    def test_to_vector_db_format_model_name(self, sample_embedded_chunk):
        result = sample_embedded_chunk.to_vector_db_format()
        assert result["embedding_model"] == "BAAI/bge-small-en-v1.5"


@pytest.fixture
def mock_embedding_model():
    mock = MagicMock()
    fake_vector = np.random.rand(384).astype(np.float32)
    mock.embed.return_value = iter([fake_vector])
    return mock


@pytest.fixture
def embedding_generator(mock_embedding_model):
    with patch("src.embeddings.embedding_generator.TextEmbedding") as MockTE:
        instance = MockTE.return_value
        instance.embed.return_value = iter([np.random.rand(384).astype(np.float32)])
        gen = EmbeddingGenerator.__new__(EmbeddingGenerator)
        gen.model_name = "BAAI/bge-small-en-v1.5"
        gen.model = instance
        gen.embedding_dim = 384
        return gen


class TestEmbeddingGenerator:
    def test_init_sets_model_name(self):
        with patch("src.embeddings.embedding_generator.TextEmbedding") as MockTE:
            MockTE.return_value.embed.return_value = iter([np.zeros(384)])
            gen = EmbeddingGenerator(model_name="BAAI/bge-small-en-v1.5")
            assert gen.model_name == "BAAI/bge-small-en-v1.5"

    def test_init_sets_embedding_dim(self):
        with patch("src.embeddings.embedding_generator.TextEmbedding") as MockTE:
            MockTE.return_value.embed.return_value = iter([np.zeros(384)])
            gen = EmbeddingGenerator()
            assert gen.embedding_dim == 384

    def test_generate_embeddings_empty_input(self, embedding_generator):
        result = embedding_generator.generate_embeddings([])
        assert result == []

    def test_generate_embeddings_returns_embedded_chunks(self, embedding_generator, sample_chunks):
        fake_vectors = [np.random.rand(384).astype(np.float32) for _ in sample_chunks]
        embedding_generator.model.embed.return_value = iter(fake_vectors)
        result = embedding_generator.generate_embeddings(sample_chunks)
        assert len(result) == len(sample_chunks)
        assert all(isinstance(ec, EmbeddedChunk) for ec in result)

    def test_generate_embeddings_shape_correct(self, embedding_generator, sample_chunks):
        fake_vectors = [np.random.rand(384).astype(np.float32) for _ in sample_chunks]
        embedding_generator.model.embed.return_value = iter(fake_vectors)
        result = embedding_generator.generate_embeddings(sample_chunks)
        for ec in result:
            assert ec.embedding.shape == (384,)
            assert ec.embedding.dtype == np.float32

    def test_generate_embeddings_preserves_chunk_order(self, embedding_generator, sample_chunks):
        fake_vectors = [np.random.rand(384).astype(np.float32) for _ in sample_chunks]
        embedding_generator.model.embed.return_value = iter(fake_vectors)
        result = embedding_generator.generate_embeddings(sample_chunks)
        for i, ec in enumerate(result):
            assert ec.chunk.chunk_index == i

    def test_generate_embeddings_model_name_stored(self, embedding_generator, sample_chunks):
        fake_vectors = [np.random.rand(384).astype(np.float32) for _ in sample_chunks]
        embedding_generator.model.embed.return_value = iter(fake_vectors)
        result = embedding_generator.generate_embeddings(sample_chunks)
        for ec in result:
            assert ec.embedding_model == "BAAI/bge-small-en-v1.5"

    def test_generate_query_embedding_returns_ndarray(self, embedding_generator):
        fake_vector = np.random.rand(384).astype(np.float32)
        embedding_generator.model.embed.return_value = iter([fake_vector])
        result = embedding_generator.generate_query_embedding("what is RAG?")
        assert isinstance(result, np.ndarray)
        assert result.dtype == np.float32

    def test_generate_query_embedding_correct_shape(self, embedding_generator):
        fake_vector = np.random.rand(384).astype(np.float32)
        embedding_generator.model.embed.return_value = iter([fake_vector])
        result = embedding_generator.generate_query_embedding("test query")
        assert result.shape == (384,)

    def test_get_embedding_dimension(self, embedding_generator):
        assert embedding_generator.get_embedding_dimension() == 384

    def test_generate_embeddings_raises_on_model_error(self, embedding_generator, sample_chunks):
        embedding_generator.model.embed.side_effect = RuntimeError("Model error")
        with pytest.raises(RuntimeError):
            embedding_generator.generate_embeddings(sample_chunks)

    def test_generate_query_embedding_raises_on_model_error(self, embedding_generator):
        embedding_generator.model.embed.side_effect = RuntimeError("Model error")
        with pytest.raises(RuntimeError):
            embedding_generator.generate_query_embedding("query")

    def test_batch_generate_embeddings_structure(self, embedding_generator, sample_chunks):
        batches = [sample_chunks[:2], sample_chunks[2:]]
        all_vectors = [np.random.rand(384).astype(np.float32) for _ in sample_chunks]
        embedding_generator.model.embed.side_effect = [
            iter(all_vectors[:2]),
            iter(all_vectors[2:]),
        ]
        result = embedding_generator.batch_generate_embeddings(batches)
        assert len(result) == 2
        assert len(result[0]) == 2
        assert len(result[1]) == 3
