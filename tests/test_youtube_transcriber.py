"""Tests for YouTubeTranscriber."""
import pytest
from unittest.mock import MagicMock, patch, call
from pathlib import Path

from src.audio_processing.youtube_transcriber import YouTubeTranscriber
from src.document_processing.doc_processor import DocumentChunk


@pytest.fixture
def transcriber():
    with patch("src.audio_processing.youtube_transcriber.aai"):
        t = YouTubeTranscriber(assemblyai_api_key="test-key")
        t.temp_dir = Path("/tmp/test_yt_transcriber")
        t.temp_dir.mkdir(exist_ok=True)
        return t


class TestExtractVideoId:
    def test_standard_url(self, transcriber):
        assert transcriber.extract_video_id("https://www.youtube.com/watch?v=dQw4w9WgXcQ") == "dQw4w9WgXcQ"

    def test_url_with_extra_params(self, transcriber):
        vid = transcriber.extract_video_id("https://www.youtube.com/watch?v=dQw4w9WgXcQ&t=42s")
        assert vid == "dQw4w9WgXcQ"

    def test_short_url(self, transcriber):
        assert transcriber.extract_video_id("https://youtu.be/dQw4w9WgXcQ") == "dQw4w9WgXcQ"

    def test_short_url_with_query(self, transcriber):
        vid = transcriber.extract_video_id("https://youtu.be/dQw4w9WgXcQ?si=abc")
        assert vid == "dQw4w9WgXcQ"

    def test_invalid_url_returns_none(self, transcriber):
        assert transcriber.extract_video_id("https://example.com/not-youtube") is None

    def test_empty_string_returns_none(self, transcriber):
        assert transcriber.extract_video_id("") is None


class TestDownloadAudio:
    def test_raises_on_invalid_url(self, transcriber):
        with pytest.raises(ValueError, match="Could not extract video ID"):
            transcriber.download_audio("https://notYoutube.com/page")

    def test_returns_cached_file_if_exists(self, transcriber, tmp_path):
        transcriber.temp_dir = tmp_path
        cached = tmp_path / "abc123.m4a"
        cached.write_bytes(b"audio")
        result = transcriber.download_audio("https://www.youtube.com/watch?v=abc123")
        assert result == str(cached)

    def test_raises_on_yt_dlp_error(self, transcriber):
        with patch("src.audio_processing.youtube_transcriber.yt_dlp.YoutubeDL") as MockYDL:
            instance = MockYDL.return_value.__enter__.return_value
            instance.download.return_value = 1
            with pytest.raises(Exception, match="yt-dlp download failed"):
                transcriber.download_audio("https://www.youtube.com/watch?v=newvideo1")

    def test_raises_when_file_not_created(self, transcriber, tmp_path):
        transcriber.temp_dir = tmp_path
        with patch("src.audio_processing.youtube_transcriber.yt_dlp.YoutubeDL") as MockYDL:
            instance = MockYDL.return_value.__enter__.return_value
            instance.download.return_value = 0
            with pytest.raises(FileNotFoundError):
                transcriber.download_audio("https://www.youtube.com/watch?v=missing11")


class TestTranscribeYouTubeVideo:
    def _make_mock_utterance(self, speaker="A", text="Hello world", start=0, end=5000):
        u = MagicMock()
        u.speaker = speaker
        u.text = text
        u.start = start
        u.end = end
        u.confidence = 0.95
        return u

    def test_returns_document_chunks(self, transcriber, tmp_path):
        transcriber.temp_dir = tmp_path
        audio_file = tmp_path / "vid123.m4a"
        audio_file.write_bytes(b"audio")

        utterance = self._make_mock_utterance()
        mock_transcript = MagicMock()

        with patch("src.audio_processing.youtube_transcriber.aai") as mock_aai:
            import assemblyai as aai
            mock_aai.TranscriptStatus.error = aai.TranscriptStatus.error
            mock_transcript.status = aai.TranscriptStatus.completed
            mock_transcript.utterances = [utterance]
            mock_aai.Transcriber.return_value.transcribe.return_value = mock_transcript
            mock_aai.TranscriptionConfig.return_value = MagicMock()

            with patch.object(transcriber, "download_audio", return_value=str(audio_file)):
                chunks = transcriber.transcribe_youtube_video(
                    "https://www.youtube.com/watch?v=vid123", cleanup_audio=False
                )

        assert len(chunks) == 1
        assert chunks[0].source_type == "youtube"

    def test_chunk_content_has_speaker_prefix(self, transcriber, tmp_path):
        transcriber.temp_dir = tmp_path
        audio_file = tmp_path / "vid456.m4a"
        audio_file.write_bytes(b"audio")

        utterance = self._make_mock_utterance(speaker="B", text="Test speech")

        with patch("src.audio_processing.youtube_transcriber.aai") as mock_aai:
            import assemblyai as aai
            mock_aai.TranscriptStatus.error = aai.TranscriptStatus.error
            mock_transcript = MagicMock()
            mock_transcript.status = aai.TranscriptStatus.completed
            mock_transcript.utterances = [utterance]
            mock_aai.Transcriber.return_value.transcribe.return_value = mock_transcript
            mock_aai.TranscriptionConfig.return_value = MagicMock()

            with patch.object(transcriber, "download_audio", return_value=str(audio_file)):
                chunks = transcriber.transcribe_youtube_video(
                    "https://www.youtube.com/watch?v=vid456", cleanup_audio=False
                )

        assert "Speaker B" in chunks[0].content
        assert "Test speech" in chunks[0].content

    def test_chunk_metadata_has_video_url(self, transcriber, tmp_path):
        transcriber.temp_dir = tmp_path
        audio_file = tmp_path / "vid789.m4a"
        audio_file.write_bytes(b"audio")
        url = "https://www.youtube.com/watch?v=vid789"

        utterance = self._make_mock_utterance()

        with patch("src.audio_processing.youtube_transcriber.aai") as mock_aai:
            import assemblyai as aai
            mock_aai.TranscriptStatus.error = aai.TranscriptStatus.error
            mock_transcript = MagicMock()
            mock_transcript.status = aai.TranscriptStatus.completed
            mock_transcript.utterances = [utterance]
            mock_aai.Transcriber.return_value.transcribe.return_value = mock_transcript
            mock_aai.TranscriptionConfig.return_value = MagicMock()

            with patch.object(transcriber, "download_audio", return_value=str(audio_file)):
                chunks = transcriber.transcribe_youtube_video(url, cleanup_audio=False)

        assert chunks[0].metadata["video_url"] == url

    def test_cleanup_removes_audio_file(self, transcriber, tmp_path):
        transcriber.temp_dir = tmp_path
        audio_file = tmp_path / "vidclean.m4a"
        audio_file.write_bytes(b"audio")

        utterance = self._make_mock_utterance()

        with patch("src.audio_processing.youtube_transcriber.aai") as mock_aai:
            import assemblyai as aai
            mock_aai.TranscriptStatus.error = aai.TranscriptStatus.error
            mock_transcript = MagicMock()
            mock_transcript.status = aai.TranscriptStatus.completed
            mock_transcript.utterances = [utterance]
            mock_aai.Transcriber.return_value.transcribe.return_value = mock_transcript
            mock_aai.TranscriptionConfig.return_value = MagicMock()

            with patch.object(transcriber, "download_audio", return_value=str(audio_file)):
                transcriber.transcribe_youtube_video(
                    "https://www.youtube.com/watch?v=vidclean", cleanup_audio=True
                )

        assert not audio_file.exists()

    def test_error_status_raises(self, transcriber, tmp_path):
        transcriber.temp_dir = tmp_path
        audio_file = tmp_path / "viderror.m4a"
        audio_file.write_bytes(b"audio")

        with patch("src.audio_processing.youtube_transcriber.aai") as mock_aai:
            import assemblyai as aai
            mock_aai.TranscriptStatus.error = aai.TranscriptStatus.error
            mock_transcript = MagicMock()
            mock_transcript.status = aai.TranscriptStatus.error
            mock_transcript.error = "Transcription failed"
            mock_aai.Transcriber.return_value.transcribe.return_value = mock_transcript
            mock_aai.TranscriptionConfig.return_value = MagicMock()

            with patch.object(transcriber, "download_audio", return_value=str(audio_file)):
                with pytest.raises(Exception, match="Transcription failed"):
                    transcriber.transcribe_youtube_video(
                        "https://www.youtube.com/watch?v=viderror"
                    )
