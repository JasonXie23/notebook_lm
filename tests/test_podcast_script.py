"""Tests for PodcastScript and PodcastScriptGenerator."""
import json
import pytest
from unittest.mock import MagicMock, patch

from src.podcast.script_generator import PodcastScript, PodcastScriptGenerator


SAMPLE_SCRIPT = [
    {"Speaker 1": "Welcome to our podcast today."},
    {"Speaker 2": "Thanks for having me here!"},
    {"Speaker 1": "Let us dive right into the topic."},
    {"Speaker 2": "Absolutely, this is very interesting."},
]


class TestPodcastScript:
    def test_get_speaker_lines_speaker1(self):
        script = PodcastScript(
            script=SAMPLE_SCRIPT,
            source_document="test.pdf",
            total_lines=4,
            estimated_duration="5 minutes",
        )
        lines = script.get_speaker_lines("Speaker 1")
        assert len(lines) == 2
        assert "Welcome to our podcast today." in lines

    def test_get_speaker_lines_speaker2(self):
        script = PodcastScript(
            script=SAMPLE_SCRIPT,
            source_document="test.pdf",
            total_lines=4,
            estimated_duration="5 minutes",
        )
        lines = script.get_speaker_lines("Speaker 2")
        assert len(lines) == 2

    def test_get_speaker_lines_unknown_speaker(self):
        script = PodcastScript(
            script=SAMPLE_SCRIPT,
            source_document="test.pdf",
            total_lines=4,
            estimated_duration="5 minutes",
        )
        assert script.get_speaker_lines("Speaker 3") == []

    def test_to_json_valid_json(self):
        script = PodcastScript(
            script=SAMPLE_SCRIPT,
            source_document="test.pdf",
            total_lines=4,
            estimated_duration="5 minutes",
        )
        json_str = script.to_json()
        data = json.loads(json_str)
        assert "script" in data
        assert "metadata" in data

    def test_to_json_metadata_fields(self):
        script = PodcastScript(
            script=SAMPLE_SCRIPT,
            source_document="my_doc.pdf",
            total_lines=4,
            estimated_duration="10 minutes",
        )
        data = json.loads(script.to_json())
        assert data["metadata"]["source_document"] == "my_doc.pdf"
        assert data["metadata"]["total_lines"] == 4
        assert data["metadata"]["estimated_duration"] == "10 minutes"

    def test_to_json_script_content(self):
        script = PodcastScript(
            script=SAMPLE_SCRIPT,
            source_document="doc.pdf",
            total_lines=4,
            estimated_duration="5 minutes",
        )
        data = json.loads(script.to_json())
        assert len(data["script"]) == 4


@pytest.fixture
def mock_openai_client():
    client = MagicMock()
    completion = MagicMock()
    completion.choices[0].message.content = json.dumps({"script": SAMPLE_SCRIPT})
    client.chat.completions.create.return_value = completion
    return client


@pytest.fixture
def generator(mock_openai_client):
    with patch("src.podcast.script_generator.OpenAI", return_value=mock_openai_client):
        return PodcastScriptGenerator(openai_api_key="test-key")


class TestPodcastScriptGenerator:
    def test_generate_script_from_text_returns_podcast_script(self, generator):
        result = generator.generate_script_from_text("Some interesting content about AI.")
        assert isinstance(result, PodcastScript)

    def test_generate_script_from_text_total_lines(self, generator):
        result = generator.generate_script_from_text("Content here.")
        assert result.total_lines == len(SAMPLE_SCRIPT)

    def test_generate_script_from_text_source_name(self, generator):
        result = generator.generate_script_from_text("Content", source_name="My Source")
        assert result.source_document == "My Source"

    def test_generate_script_from_text_duration(self, generator):
        result = generator.generate_script_from_text("Content", target_duration="15 minutes")
        assert result.estimated_duration == "15 minutes"

    def test_generate_script_from_website_returns_script(self, generator):
        mock_chunks = [MagicMock(content=f"Chunk {i}") for i in range(3)]
        result = generator.generate_script_from_website(
            mock_chunks, source_url="https://example.com"
        )
        assert isinstance(result, PodcastScript)
        assert result.source_document == "https://example.com"

    def test_generate_script_from_website_no_content_raises(self, generator):
        with pytest.raises(ValueError, match="No website content provided"):
            generator.generate_script_from_website([], source_url="https://example.com")

    def test_generate_script_from_document(self, generator, tmp_path):
        doc_file = tmp_path / "doc.txt"
        doc_file.write_text("This is content about machine learning and AI. " * 20)
        result = generator.generate_script_from_document(str(doc_file))
        assert isinstance(result, PodcastScript)

    def test_generate_script_from_empty_document_raises(self, generator, tmp_path):
        doc_file = tmp_path / "empty.txt"
        doc_file.write_text("")
        with pytest.raises(ValueError, match="No content extracted"):
            generator.generate_script_from_document(str(doc_file))


class TestValidateAndCleanScript:
    def test_adds_period_to_incomplete_sentence(self, generator):
        script = [{"Speaker 1": "Hello"}, {"Speaker 2": "World"}]
        cleaned = generator._validate_and_clean_script(script)
        assert all(d[list(d.keys())[0]].endswith((".", "!", "?")) for d in cleaned)

    def test_skips_empty_dialogue(self, generator):
        script = [
            {"Speaker 1": "Hello there."},
            {"Speaker 2": ""},
            {"Speaker 1": "Anyone there?"},
        ]
        cleaned = generator._validate_and_clean_script(script)
        assert len(cleaned) == 2

    def test_normalizes_speaker_names(self, generator):
        script = [
            {"Host 1": "Hello."},
            {"Host 2": "Hi there."},
        ]
        cleaned = generator._validate_and_clean_script(script)
        speakers = [list(d.keys())[0] for d in cleaned]
        assert all(s in ("Speaker 1", "Speaker 2") for s in speakers)

    def test_raises_when_script_too_short(self, generator):
        with pytest.raises(ValueError, match="too short"):
            generator._validate_and_clean_script([{"Speaker 1": "Hi."}])

    def test_raises_on_empty_script(self, generator):
        with pytest.raises(ValueError):
            generator._validate_and_clean_script([])

    def test_skips_invalid_items(self, generator):
        script = [
            {"Speaker 1": "Valid line."},
            "invalid string",
            {"Speaker 2": "Another valid line."},
        ]
        cleaned = generator._validate_and_clean_script(script)
        assert len(cleaned) == 2

    def test_json_decode_error_fallback(self, generator, mock_openai_client):
        valid_json = json.dumps({"script": SAMPLE_SCRIPT})
        mock_openai_client.chat.completions.create.return_value.choices[
            0
        ].message.content = f"```json\n{valid_json}\n```"
        result = generator.generate_script_from_text("Content")
        assert isinstance(result, PodcastScript)
