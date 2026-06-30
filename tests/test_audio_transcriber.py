"""Tests for SpeakerSegment and AudioTranscriber."""
import pytest
from unittest.mock import MagicMock, patch
from pathlib import Path

from src.audio_processing.audio_transcriber import SpeakerSegment, AudioTranscriber
from src.document_processing.doc_processor import DocumentChunk


class TestSpeakerSegment:
    def test_get_timestamp_str_format(self):
        seg = SpeakerSegment(speaker="A", start_time=65.0, end_time=130.5, text="Hello", confidence=0.95)
        ts = seg.get_timestamp_str()
        assert ts == "[01:05 - 02:10]"

    def test_get_timestamp_str_zero(self):
        seg = SpeakerSegment(speaker="A", start_time=0.0, end_time=30.0, text="Hi", confidence=0.9)
        ts = seg.get_timestamp_str()
        assert ts == "[00:00 - 00:30]"

    def test_get_timestamp_str_large_value(self):
        seg = SpeakerSegment(speaker="B", start_time=3600.0, end_time=3661.0, text="End", confidence=0.8)
        ts = seg.get_timestamp_str()
        assert ts == "[60:00 - 61:01]"


def make_mock_transcript(text="Hello world.", utterances=None, status="completed"):
    transcript = MagicMock()
    transcript.text = text
    transcript.audio_duration = 60.0
    transcript.confidence = 0.95
    transcript.audio_url = "http://example.com/audio.mp3"
    transcript.id = "transcript_abc123"
    import assemblyai as aai
    transcript.status = aai.TranscriptStatus.completed
    transcript.utterances = utterances
    return transcript


@pytest.fixture
def mock_aai():
    with patch("src.audio_processing.audio_transcriber.aai") as mock:
        mock.TranscriptStatus.error = "error"
        mock.TranscriptStatus.completed = "completed"
        yield mock


@pytest.fixture
def transcriber():
    with patch("src.audio_processing.audio_transcriber.aai"):
        return AudioTranscriber(api_key="test-key")


class TestAudioTranscriberValidation:
    def test_file_not_found_raises(self, transcriber, tmp_path):
        with pytest.raises(FileNotFoundError):
            transcriber.transcribe_audio(str(tmp_path / "nonexistent.mp3"))

    def test_unsupported_format_raises(self, transcriber, tmp_path):
        bad_file = tmp_path / "audio.xyz"
        bad_file.write_bytes(b"data")
        with pytest.raises(ValueError, match="Unsupported audio format"):
            transcriber.transcribe_audio(str(bad_file))

    def test_supported_formats_include_common_types(self, transcriber):
        assert ".mp3" in transcriber.supported_formats
        assert ".wav" in transcriber.supported_formats
        assert ".m4a" in transcriber.supported_formats
        assert ".mp4" in transcriber.supported_formats


class TestAudioTranscriberTranscription:
    def test_transcribe_audio_returns_chunks(self, transcriber, tmp_path):
        audio_file = tmp_path / "test.mp3"
        audio_file.write_bytes(b"audio data")

        mock_utterance = MagicMock()
        mock_utterance.speaker = "A"
        mock_utterance.text = "Hello world. This is a test."
        mock_utterance.start = 0
        mock_utterance.end = 5000

        mock_transcript = MagicMock()
        import assemblyai as aai
        mock_transcript.status = aai.TranscriptStatus.completed
        mock_transcript.audio_duration = 10.0
        mock_transcript.confidence = 0.95
        mock_transcript.audio_url = "http://example.com"
        mock_transcript.id = "tid123"
        mock_transcript.utterances = [mock_utterance]

        mock_transcriber_instance = MagicMock()
        mock_transcriber_instance.transcribe.return_value = mock_transcript

        with patch("src.audio_processing.audio_transcriber.aai") as mock_aai:
            mock_aai.TranscriptStatus.completed = aai.TranscriptStatus.completed
            mock_aai.TranscriptStatus.error = aai.TranscriptStatus.error
            mock_aai.TranscriptionConfig.return_value = MagicMock()
            mock_aai.Transcriber.return_value = mock_transcriber_instance

            chunks = transcriber.transcribe_audio(str(audio_file))

        assert len(chunks) >= 1
        assert all(isinstance(c, DocumentChunk) for c in chunks)
        assert all(c.source_type == "audio" for c in chunks)

    def test_transcribe_audio_error_status_raises(self, transcriber, tmp_path):
        audio_file = tmp_path / "test.wav"
        audio_file.write_bytes(b"audio data")

        mock_transcript = MagicMock()
        mock_transcript.error = "Transcription failed"

        with patch("src.audio_processing.audio_transcriber.aai") as mock_aai:
            import assemblyai as aai
            mock_aai.TranscriptStatus.error = aai.TranscriptStatus.error
            mock_transcript.status = aai.TranscriptStatus.error
            mock_transcriber_instance = MagicMock()
            mock_transcriber_instance.transcribe.return_value = mock_transcript
            mock_aai.Transcriber.return_value = mock_transcriber_instance
            mock_aai.TranscriptionConfig.return_value = MagicMock()

            with pytest.raises(Exception, match="Transcription failed"):
                transcriber.transcribe_audio(str(audio_file))


class TestAudioTranscriberHelpers:
    def test_format_milliseconds_zero(self, transcriber):
        assert transcriber._format_milliseconds(0) == "00:00"

    def test_format_milliseconds_one_minute(self, transcriber):
        assert transcriber._format_milliseconds(60000) == "01:00"

    def test_format_milliseconds_complex(self, transcriber):
        assert transcriber._format_milliseconds(90500) == "01:30"

    def test_batch_transcribe_returns_list(self, transcriber, tmp_path):
        audio1 = tmp_path / "a1.mp3"
        audio1.write_bytes(b"data")
        audio2 = tmp_path / "a2.mp3"
        audio2.write_bytes(b"data")

        with patch.object(transcriber, "transcribe_audio") as mock_ta:
            mock_ta.side_effect = [
                [MagicMock(spec=DocumentChunk)],
                Exception("Failed"),
            ]
            results = transcriber.batch_transcribe([str(audio1), str(audio2)])

        assert len(results) == 2
        assert len(results[0]) == 1
        assert results[1] == []
