"""Tests for RAGResult and RAGGenerator."""
import pytest
import numpy as np
from unittest.mock import MagicMock, patch

from src.generation.rag import RAGResult, RAGGenerator


class TestRAGResult:
    def test_get_citation_summary_no_sources(self):
        result = RAGResult(
            query="test query",
            response="some response",
            sources_used=[],
            retrieval_count=0,
        )
        assert result.get_citation_summary() == "No sources cited"

    def test_get_citation_summary_with_sources(self):
        result = RAGResult(
            query="test",
            response="answer",
            sources_used=[
                {"source_file": "doc.pdf", "source_type": "pdf", "page_number": 1},
                {"source_file": "notes.txt", "source_type": "txt"},
            ],
            retrieval_count=2,
        )
        summary = result.get_citation_summary()
        assert "doc.pdf" in summary
        assert "notes.txt" in summary

    def test_get_citation_summary_includes_page(self):
        result = RAGResult(
            query="test",
            response="answer",
            sources_used=[{"source_file": "doc.pdf", "source_type": "pdf", "page_number": 5}],
            retrieval_count=1,
        )
        summary = result.get_citation_summary()
        assert "Page 5" in summary

    def test_get_citation_summary_no_page_omits_page_label(self):
        result = RAGResult(
            query="test",
            response="answer",
            sources_used=[{"source_file": "audio.mp3", "source_type": "audio"}],
            retrieval_count=1,
        )
        summary = result.get_citation_summary()
        assert "Page" not in summary

    def test_generation_tokens_optional(self):
        result = RAGResult(
            query="q",
            response="r",
            sources_used=[],
            retrieval_count=0,
        )
        assert result.generation_tokens is None


@pytest.fixture
def mock_embedding_gen():
    gen = MagicMock()
    gen.generate_query_embedding.return_value = np.random.rand(384).astype(np.float32)
    return gen


@pytest.fixture
def mock_vector_db(mock_search_results):
    db = MagicMock()
    db.search.return_value = mock_search_results
    return db


@pytest.fixture
def mock_openai_client():
    client = MagicMock()
    completion = MagicMock()
    completion.choices[0].message.content = "Generated answer with [1] and [2]."
    client.chat.completions.create.return_value = completion
    return client


@pytest.fixture
def rag_generator(mock_embedding_gen, mock_vector_db, mock_openai_client):
    with patch("src.generation.rag.OpenAI", return_value=mock_openai_client):
        gen = RAGGenerator(
            embedding_generator=mock_embedding_gen,
            vector_db=mock_vector_db,
            openai_api_key="test-key",
            model_name="gpt-4o-mini",
        )
    return gen


class TestRAGGenerator:
    def test_generate_response_empty_query(self, rag_generator):
        result = rag_generator.generate_response("   ")
        assert "valid question" in result.response.lower()
        assert result.retrieval_count == 0

    def test_generate_response_returns_rag_result(self, rag_generator):
        result = rag_generator.generate_response("What is RAG?")
        assert isinstance(result, RAGResult)

    def test_generate_response_calls_embedding(self, rag_generator, mock_embedding_gen):
        rag_generator.generate_response("What is RAG?")
        mock_embedding_gen.generate_query_embedding.assert_called_once_with("What is RAG?")

    def test_generate_response_calls_vector_search(self, rag_generator, mock_vector_db):
        rag_generator.generate_response("What is RAG?")
        mock_vector_db.search.assert_called_once()

    def test_generate_response_calls_llm(self, rag_generator, mock_openai_client):
        rag_generator.generate_response("What is RAG?")
        mock_openai_client.chat.completions.create.assert_called_once()

    def test_generate_response_no_search_results(self, rag_generator, mock_vector_db):
        mock_vector_db.search.return_value = []
        result = rag_generator.generate_response("What is RAG?")
        assert result.retrieval_count == 0
        assert "couldn't find" in result.response.lower()

    def test_generate_response_includes_sources(self, rag_generator):
        result = rag_generator.generate_response("What is RAG?")
        assert len(result.sources_used) > 0

    def test_generate_response_retrieval_count(self, rag_generator, mock_search_results):
        result = rag_generator.generate_response("What is RAG?")
        assert result.retrieval_count == len(mock_search_results)

    def test_generate_response_handles_llm_error(self, rag_generator, mock_openai_client):
        mock_openai_client.chat.completions.create.side_effect = Exception("API error")
        result = rag_generator.generate_response("What is RAG?")
        assert "error" in result.response.lower()
        assert result.sources_used == []

    def test_generate_summary_returns_rag_result(self, rag_generator):
        result = rag_generator.generate_summary()
        assert isinstance(result, RAGResult)
        assert result.query == "Document Summary"

    def test_generate_summary_no_documents(self, rag_generator, mock_vector_db):
        mock_vector_db.search.return_value = []
        result = rag_generator.generate_summary()
        assert "No documents" in result.response

    def test_generate_summary_length_short(self, rag_generator, mock_openai_client):
        rag_generator.generate_summary(summary_length="short")
        prompt_arg = mock_openai_client.chat.completions.create.call_args[1]["messages"][0]["content"]
        assert "2-3 paragraph" in prompt_arg

    def test_generate_summary_length_long(self, rag_generator, mock_openai_client):
        rag_generator.generate_summary(summary_length="long")
        prompt_arg = mock_openai_client.chat.completions.create.call_args[1]["messages"][0]["content"]
        assert "detailed" in prompt_arg

    def test_format_context_with_citations_truncates_by_chars(self, rag_generator, mock_search_results):
        context, sources = rag_generator._format_context_with_citations(
            mock_search_results, max_chunks=10, max_context_chars=50
        )
        assert len(context) <= 150

    def test_format_context_with_citations_citation_refs(self, rag_generator, mock_search_results):
        context, sources = rag_generator._format_context_with_citations(
            mock_search_results, max_chunks=10, max_context_chars=4000
        )
        assert "[1]" in context
        assert sources[0]["reference"] == "[1]"

    def test_create_rag_prompt_contains_query(self, rag_generator):
        prompt = rag_generator._create_rag_prompt("my question", "some context")
        assert "my question" in prompt

    def test_create_rag_prompt_contains_context(self, rag_generator):
        prompt = rag_generator._create_rag_prompt("q", "important context here")
        assert "important context here" in prompt
