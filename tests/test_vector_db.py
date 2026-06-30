"""Tests for MilvusVectorDB."""
import pytest
import numpy as np
from unittest.mock import MagicMock, patch, call

from src.vector_database.milvus_vector_db import MilvusVectorDB
from src.embeddings.embedding_generator import EmbeddedChunk
from src.document_processing.doc_processor import DocumentChunk


@pytest.fixture
def mock_milvus_client():
    client = MagicMock()
    client.has_collection.return_value = False
    client.create_schema.return_value = MagicMock()
    return client


@pytest.fixture
def vector_db(mock_milvus_client):
    with patch("src.vector_database.milvus_vector_db.MilvusClient", return_value=mock_milvus_client):
        db = MilvusVectorDB(db_path=":memory:", collection_name="test_col", embedding_dim=384)
    return db


@pytest.fixture
def sample_embedded_chunks():
    chunks = []
    for i in range(3):
        chunk = DocumentChunk(
            content=f"Test content {i}",
            source_file="test.pdf",
            source_type="pdf",
            page_number=i + 1,
            chunk_index=i,
            start_char=i * 50,
            end_char=(i + 1) * 50 - 1,
            metadata={"total_pages": 5},
        )
        ec = EmbeddedChunk(
            chunk=chunk,
            embedding=np.random.rand(384).astype(np.float32),
            embedding_model="BAAI/bge-small-en-v1.5",
        )
        chunks.append(ec)
    return chunks


class TestMilvusVectorDBInit:
    def test_init_creates_collection_when_not_exists(self, mock_milvus_client):
        mock_milvus_client.has_collection.return_value = False
        with patch("src.vector_database.milvus_vector_db.MilvusClient", return_value=mock_milvus_client):
            MilvusVectorDB(db_path=":memory:", collection_name="new_col", embedding_dim=384)
        mock_milvus_client.create_collection.assert_called_once()

    def test_init_skips_creation_when_collection_exists(self, mock_milvus_client):
        mock_milvus_client.has_collection.return_value = True
        with patch("src.vector_database.milvus_vector_db.MilvusClient", return_value=mock_milvus_client):
            db = MilvusVectorDB(db_path=":memory:", collection_name="existing_col", embedding_dim=384)
        mock_milvus_client.create_collection.assert_not_called()
        assert db.collection_exists is True

    def test_init_raises_on_client_failure(self):
        with patch("src.vector_database.milvus_vector_db.MilvusClient", side_effect=Exception("Connection refused")):
            with pytest.raises(Exception, match="Connection refused"):
                MilvusVectorDB()


class TestMilvusVectorDBInsert:
    def test_insert_empty_list_returns_empty(self, vector_db):
        result = vector_db.insert_embeddings([])
        assert result == []

    def test_insert_returns_ids(self, vector_db, sample_embedded_chunks):
        vector_db.client.insert.return_value = MagicMock()
        result = vector_db.insert_embeddings(sample_embedded_chunks)
        assert len(result) == 3

    def test_insert_calls_milvus_insert(self, vector_db, sample_embedded_chunks):
        vector_db.client.insert.return_value = MagicMock()
        vector_db.insert_embeddings(sample_embedded_chunks)
        vector_db.client.insert.assert_called_once()

    def test_insert_replaces_none_page_number(self, vector_db, sample_embedded_chunks):
        sample_embedded_chunks[0].chunk.page_number = None
        vector_db.client.insert.return_value = MagicMock()
        vector_db.insert_embeddings(sample_embedded_chunks)
        call_args = vector_db.client.insert.call_args[1]["data"]
        assert call_args[0]["page_number"] == -1

    def test_insert_replaces_none_start_char(self, vector_db, sample_embedded_chunks):
        sample_embedded_chunks[0].chunk.start_char = None
        vector_db.client.insert.return_value = MagicMock()
        vector_db.insert_embeddings(sample_embedded_chunks)
        call_args = vector_db.client.insert.call_args[1]["data"]
        assert call_args[0]["start_char"] == -1

    def test_insert_raises_on_client_error(self, vector_db, sample_embedded_chunks):
        vector_db.client.insert.side_effect = Exception("Insert failed")
        with pytest.raises(Exception, match="Insert failed"):
            vector_db.insert_embeddings(sample_embedded_chunks)


class TestMilvusVectorDBSearch:
    def test_search_returns_formatted_results(self, vector_db, mock_search_results):
        raw_result = [
            [
                {
                    "id": r["id"],
                    "distance": r["score"],
                    "entity": {
                        "content": r["content"],
                        "source_file": r["citation"]["source_file"],
                        "source_type": r["citation"]["source_type"],
                        "page_number": r["citation"]["page_number"],
                        "chunk_index": r["citation"]["chunk_index"],
                        "start_char": r["citation"]["start_char"],
                        "end_char": r["citation"]["end_char"],
                        "metadata": r["metadata"],
                        "embedding_model": r["embedding_model"],
                    },
                }
                for r in mock_search_results
            ]
        ]
        vector_db.client.search.return_value = raw_result
        query_vector = np.random.rand(384).tolist()
        results = vector_db.search(query_vector, limit=5)
        assert len(results) == 2
        assert "id" in results[0]
        assert "score" in results[0]
        assert "content" in results[0]
        assert "citation" in results[0]

    def test_search_page_number_none_when_sentinel(self, vector_db):
        raw_result = [
            [
                {
                    "id": "chunk_0",
                    "distance": 0.9,
                    "entity": {
                        "content": "test",
                        "source_file": "doc.pdf",
                        "source_type": "pdf",
                        "page_number": -1,
                        "chunk_index": 0,
                        "start_char": -1,
                        "end_char": -1,
                        "metadata": {},
                        "embedding_model": "BAAI/bge-small-en-v1.5",
                    },
                }
            ]
        ]
        vector_db.client.search.return_value = raw_result
        results = vector_db.search([0.0] * 384, limit=1)
        assert results[0]["citation"]["page_number"] is None
        assert results[0]["citation"]["start_char"] is None

    def test_search_returns_empty_list_when_no_results(self, vector_db):
        vector_db.client.search.return_value = [[]]
        results = vector_db.search([0.0] * 384, limit=5)
        assert results == []

    def test_search_raises_on_client_error(self, vector_db):
        vector_db.client.search.side_effect = Exception("Search error")
        with pytest.raises(Exception, match="Search error"):
            vector_db.search([0.0] * 384, limit=5)


class TestMilvusVectorDBGetChunkById:
    def test_get_chunk_returns_dict(self, vector_db):
        vector_db.client.query.return_value = [
            {
                "id": "chunk_abc",
                "content": "test content",
                "metadata": {"key": "value"},
                "source_file": "doc.pdf",
                "source_type": "pdf",
                "page_number": 1,
                "chunk_index": 0,
            }
        ]
        result = vector_db.get_chunk_by_id("chunk_abc")
        assert result is not None
        assert result["id"] == "chunk_abc"
        assert result["content"] == "test content"

    def test_get_chunk_returns_none_when_not_found(self, vector_db):
        vector_db.client.query.return_value = []
        result = vector_db.get_chunk_by_id("nonexistent_id")
        assert result is None

    def test_get_chunk_returns_none_when_collection_not_exists(self, vector_db):
        vector_db.collection_exists = False
        result = vector_db.get_chunk_by_id("some_id")
        assert result is None

    def test_get_chunk_returns_none_on_error(self, vector_db):
        vector_db.client.query.side_effect = Exception("Query error")
        result = vector_db.get_chunk_by_id("chunk_id")
        assert result is None


class TestMilvusVectorDBMisc:
    def test_delete_collection_drops_if_exists(self, vector_db):
        vector_db.client.has_collection.return_value = True
        vector_db.delete_collection()
        vector_db.client.drop_collection.assert_called_once_with(
            collection_name=vector_db.collection_name
        )
        assert vector_db.collection_exists is False

    def test_delete_collection_noop_if_not_exists(self, vector_db):
        vector_db.client.has_collection.return_value = False
        vector_db.delete_collection()
        vector_db.client.drop_collection.assert_not_called()

    def test_close_calls_client_close(self, vector_db):
        vector_db.close()
        vector_db.client.close.assert_called_once()

    def test_create_index_raises_when_no_collection(self, vector_db):
        vector_db.collection_exists = False
        with pytest.raises(Exception):
            vector_db.create_index()
