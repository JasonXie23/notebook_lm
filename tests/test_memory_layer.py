"""Tests for NotebookMemoryLayer."""
import pytest
from unittest.mock import MagicMock, patch, call

from src.memory.memory_layer import NotebookMemoryLayer, ConversationTurn
from src.generation.rag import RAGResult


@pytest.fixture
def mock_zep_client():
    client = MagicMock()
    client.user.get.return_value = MagicMock()
    client.thread.get.return_value = MagicMock()
    return client


@pytest.fixture
def mock_zep_storage():
    return MagicMock()


@pytest.fixture
def memory_layer(mock_zep_client, mock_zep_storage):
    with patch("src.memory.memory_layer.Zep", return_value=mock_zep_client):
        with patch("src.memory.memory_layer.ZepUserStorage", return_value=mock_zep_storage):
            layer = NotebookMemoryLayer(
                user_id="test_user",
                session_id="test_session",
                zep_api_key="test-key",
                create_new_session=False,
            )
    layer.storage = mock_zep_storage
    layer.zep_client = mock_zep_client
    return layer


@pytest.fixture
def sample_rag_result():
    return RAGResult(
        query="What is RAG?",
        response="RAG stands for Retrieval-Augmented Generation [1].",
        sources_used=[
            {"source_file": "paper.pdf", "source_type": "pdf", "page_number": 3, "relevance_score": 0.95},
            {"source_file": "notes.txt", "source_type": "txt", "relevance_score": 0.80},
        ],
        retrieval_count=5,
    )


class TestConversationTurn:
    def test_dataclass_fields(self):
        turn = ConversationTurn(
            user_query="Hello?",
            assistant_response="Hi!",
            sources_used=[],
            timestamp="2024-01-01T00:00:00",
            session_id="sess_123",
        )
        assert turn.user_query == "Hello?"
        assert turn.session_id == "sess_123"


class TestNotebookMemoryLayerInit:
    def test_creates_user_when_not_exists(self, mock_zep_client, mock_zep_storage):
        mock_zep_client.user.get.side_effect = Exception("User not found")
        with patch("src.memory.memory_layer.Zep", return_value=mock_zep_client):
            with patch("src.memory.memory_layer.ZepUserStorage", return_value=mock_zep_storage):
                NotebookMemoryLayer(
                    user_id="new_user",
                    session_id="new_session",
                    zep_api_key="test-key",
                )
        mock_zep_client.user.add.assert_called_once_with(user_id="new_user")

    def test_creates_session_when_not_exists(self, mock_zep_client, mock_zep_storage):
        mock_zep_client.thread.get.side_effect = Exception("Session not found")
        with patch("src.memory.memory_layer.Zep", return_value=mock_zep_client):
            with patch("src.memory.memory_layer.ZepUserStorage", return_value=mock_zep_storage):
                NotebookMemoryLayer(
                    user_id="user1",
                    session_id="sess1",
                    zep_api_key="test-key",
                )
        mock_zep_client.thread.create.assert_called()

    def test_raises_on_zep_connection_failure(self):
        with patch("src.memory.memory_layer.Zep", side_effect=Exception("Connection refused")):
            with pytest.raises(Exception, match="Connection refused"):
                NotebookMemoryLayer(
                    user_id="user",
                    session_id="sess",
                    zep_api_key="bad-key",
                )


class TestSaveConversationTurn:
    def test_saves_user_and_assistant_messages(self, memory_layer, sample_rag_result):
        memory_layer.save_conversation_turn(sample_rag_result)
        assert memory_layer.storage.save.call_count >= 2

    def test_first_save_is_user_query(self, memory_layer, sample_rag_result):
        memory_layer.save_conversation_turn(sample_rag_result)
        first_call_args = memory_layer.storage.save.call_args_list[0]
        assert first_call_args[0][0] == "What is RAG?"

    def test_second_save_is_assistant_response(self, memory_layer, sample_rag_result):
        memory_layer.save_conversation_turn(sample_rag_result)
        second_call_args = memory_layer.storage.save.call_args_list[1]
        assert "RAG stands for" in second_call_args[0][0]

    def test_assistant_metadata_includes_sources_count(self, memory_layer, sample_rag_result):
        memory_layer.save_conversation_turn(sample_rag_result)
        second_call_kwargs = memory_layer.storage.save.call_args_list[1][1]
        assert second_call_kwargs["metadata"]["sources_count"] == 2

    def test_saves_source_context(self, memory_layer, sample_rag_result):
        memory_layer.save_conversation_turn(sample_rag_result)
        assert memory_layer.storage.save.call_count >= 3

    def test_raises_on_storage_error(self, memory_layer, sample_rag_result):
        memory_layer.storage.save.side_effect = Exception("Storage error")
        with pytest.raises(Exception, match="Storage error"):
            memory_layer.save_conversation_turn(sample_rag_result)


class TestSaveUserPreferences:
    def test_saves_preferences(self, memory_layer):
        prefs = {"response_length": "detailed", "citation_style": "academic"}
        memory_layer.save_user_preferences(prefs)
        memory_layer.storage.save.assert_called_once()
        saved_content = memory_layer.storage.save.call_args[0][0]
        assert "response_length" in saved_content

    def test_metadata_has_preferences_type(self, memory_layer):
        memory_layer.save_user_preferences({"key": "value"})
        metadata = memory_layer.storage.save.call_args[1]["metadata"]
        assert metadata["type"] == "preferences"


class TestSaveDocumentMetadata:
    def test_saves_document_info(self, memory_layer):
        doc_info = {"name": "research.pdf", "pages": 42, "type": "pdf"}
        memory_layer.save_document_metadata(doc_info)
        memory_layer.storage.save.assert_called_once()
        saved_content = memory_layer.storage.save.call_args[0][0]
        assert "research.pdf" in saved_content

    def test_metadata_has_correct_type(self, memory_layer):
        memory_layer.save_document_metadata({"name": "doc.pdf"})
        metadata = memory_layer.storage.save.call_args[1]["metadata"]
        assert metadata["type"] == "document_metadata"


class TestGetConversationContext:
    def test_returns_context_string(self, memory_layer):
        mock_memory = MagicMock()
        mock_memory.context = "Previous conversation summary"
        memory_layer.zep_client.thread.get_user_context.return_value = mock_memory
        result = memory_layer.get_conversation_context()
        assert result == "Previous conversation summary"

    def test_returns_empty_string_when_no_context(self, memory_layer):
        mock_memory = MagicMock()
        mock_memory.context = None
        memory_layer.zep_client.thread.get_user_context.return_value = mock_memory
        result = memory_layer.get_conversation_context()
        assert result == ""

    def test_returns_fallback_on_error(self, memory_layer):
        memory_layer.zep_client.thread.get_user_context.side_effect = Exception("Network error")
        result = memory_layer.get_conversation_context()
        assert "No conversation context" in result


class TestGetRelevantMemory:
    def test_returns_list_of_memories(self, memory_layer):
        mock_episode = MagicMock()
        mock_episode.content = "Relevant content"
        mock_episode.role_type = "user"
        mock_episode.score = 0.9
        mock_episode.thread_id = "thread_1"
        mock_episode.session_id = "sess_1"
        mock_episode.created_at = "2024-01-01"

        mock_result = MagicMock()
        mock_result.episodes = [mock_episode]
        memory_layer.zep_client.graph.search.return_value = mock_result

        result = memory_layer.get_relevant_memory("RAG retrieval")
        assert len(result) == 1
        assert result[0]["content"] == "Relevant content"

    def test_returns_empty_list_on_error(self, memory_layer):
        memory_layer.zep_client.graph.search.side_effect = Exception("Search error")
        result = memory_layer.get_relevant_memory("query")
        assert result == []


class TestGetSessionSummary:
    def test_returns_summary_dict(self, memory_layer):
        mock_message_u = MagicMock()
        mock_message_u.role = "user"
        mock_message_u.created_at = "2024-01-01"
        mock_message_a = MagicMock()
        mock_message_a.role = "assistant"
        mock_message_a.created_at = "2024-01-01"

        mock_thread = MagicMock()
        mock_thread.messages = [mock_message_u, mock_message_a]
        memory_layer.zep_client.thread.get.return_value = mock_thread
        with patch.object(memory_layer, "get_conversation_context", return_value="some context"):
            summary = memory_layer.get_session_summary()

        assert summary["total_messages"] == 2
        assert summary["user_messages"] == 1
        assert summary["assistant_messages"] == 1

    def test_returns_zero_count_on_empty_session(self, memory_layer):
        mock_thread = MagicMock()
        mock_thread.messages = None
        memory_layer.zep_client.thread.get.return_value = mock_thread
        summary = memory_layer.get_session_summary()
        assert summary["message_count"] == 0

    def test_returns_error_dict_on_exception(self, memory_layer):
        memory_layer.zep_client.thread.get.side_effect = Exception("Thread error")
        summary = memory_layer.get_session_summary()
        assert "error" in summary


class TestCreateSourcesSummary:
    def test_no_sources_returns_no_sources_string(self, memory_layer):
        result = memory_layer._create_sources_summary([])
        assert result == "No sources used"

    def test_single_source_summary(self, memory_layer):
        sources = [{"source_file": "doc.pdf", "source_type": "pdf"}]
        result = memory_layer._create_sources_summary(sources)
        assert "doc.pdf" in result

    def test_multiple_sources_truncated_after_three(self, memory_layer):
        sources = [
            {"source_file": f"doc{i}.pdf", "source_type": "pdf"} for i in range(5)
        ]
        result = memory_layer._create_sources_summary(sources)
        assert "more" in result
