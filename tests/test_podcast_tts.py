"""Tests for PodcastTTSGenerator."""
import pytest
import numpy as np
from unittest.mock import MagicMock, patch, call
from pathlib import Path

from src.podcast.script_generator import PodcastScript


SAMPLE_SCRIPT_DATA = [
    {"Speaker 1": "Welcome to the show."},
    {"Speaker 2": "Thanks for having me."},
    {"Speaker 1": "Let us begin."},
]

SAMPLE_PODCAST_SCRIPT = PodcastScript(
    script=SAMPLE_SCRIPT_DATA,
    source_document="test.pdf",
    total_lines=3,
    estimated_duration="2 minutes",
)


@pytest.fixture
def mock_kokoro_pipeline():
    pipeline = MagicMock()
    fake_audio = np.zeros(24000, dtype=np.float32)
    pipeline.return_value = iter([(None, None, fake_audio)])
    return pipeline


@pytest.fixture
def tts_generator(mock_kokoro_pipeline, tmp_path):
    with patch("src.podcast.text_to_speech.KPipeline", mock_kokoro_pipeline):
        from src.podcast.text_to_speech import PodcastTTSGenerator
        gen = PodcastTTSGenerator.__new__(PodcastTTSGenerator)
        gen.sample_rate = 24000
        gen.pipeline = mock_kokoro_pipeline
        gen.speaker_voices = {"Speaker 1": "af_heart", "Speaker 2": "am_liam"}
        return gen


class TestPodcastTTSImport:
    def test_raises_import_error_when_kokoro_missing(self):
        with patch("src.podcast.text_to_speech.KPipeline", None):
            from src.podcast.text_to_speech import PodcastTTSGenerator
            with pytest.raises(ImportError, match="Kokoro TTS not available"):
                PodcastTTSGenerator()


class TestCleanTextForTTS:
    def test_strips_whitespace(self, tts_generator):
        result = tts_generator._clean_text_for_tts("  hello  ")
        assert result == "hello."

    def test_replaces_triple_dots(self, tts_generator):
        result = tts_generator._clean_text_for_tts("Wait...")
        assert "..." not in result
        assert result == "Wait."

    def test_replaces_double_exclamation(self, tts_generator):
        result = tts_generator._clean_text_for_tts("Wow!!")
        assert result == "Wow!"

    def test_replaces_double_question(self, tts_generator):
        result = tts_generator._clean_text_for_tts("Really??")
        assert result == "Really?"

    def test_appends_period_when_no_punctuation(self, tts_generator):
        result = tts_generator._clean_text_for_tts("Hello world")
        assert result.endswith(".")

    def test_preserves_existing_ending_period(self, tts_generator):
        result = tts_generator._clean_text_for_tts("Hello world.")
        assert result.count(".") == 1

    def test_preserves_question_mark(self, tts_generator):
        result = tts_generator._clean_text_for_tts("How are you?")
        assert result.endswith("?")

    def test_preserves_exclamation(self, tts_generator):
        result = tts_generator._clean_text_for_tts("Great!")
        assert result.endswith("!")


class TestGenerateSingleSegment:
    def test_returns_ndarray(self, tts_generator, mock_kokoro_pipeline):
        fake_audio = np.zeros(24000, dtype=np.float32)
        mock_kokoro_pipeline.return_value = iter([(None, None, fake_audio)])
        result = tts_generator._generate_single_segment("Speaker 1", "Hello world.")
        assert isinstance(result, np.ndarray)

    def test_uses_correct_voice_for_speaker1(self, tts_generator, mock_kokoro_pipeline):
        fake_audio = np.zeros(24000, dtype=np.float32)
        mock_kokoro_pipeline.return_value = iter([(None, None, fake_audio)])
        tts_generator._generate_single_segment("Speaker 1", "Hello.")
        mock_kokoro_pipeline.assert_called_with("Hello.", voice="af_heart")

    def test_uses_correct_voice_for_speaker2(self, tts_generator, mock_kokoro_pipeline):
        fake_audio = np.zeros(24000, dtype=np.float32)
        mock_kokoro_pipeline.return_value = iter([(None, None, fake_audio)])
        tts_generator._generate_single_segment("Speaker 2", "Hello.")
        mock_kokoro_pipeline.assert_called_with("Hello.", voice="am_liam")

    def test_unknown_speaker_defaults_to_female_voice(self, tts_generator, mock_kokoro_pipeline):
        fake_audio = np.zeros(24000, dtype=np.float32)
        mock_kokoro_pipeline.return_value = iter([(None, None, fake_audio)])
        tts_generator._generate_single_segment("Unknown Speaker", "Hello.")
        mock_kokoro_pipeline.assert_called_with("Hello.", voice="af_heart")

    def test_concatenates_multiple_audio_chunks(self, tts_generator, mock_kokoro_pipeline):
        chunk1 = np.ones(12000, dtype=np.float32)
        chunk2 = np.ones(12000, dtype=np.float32) * 2
        mock_kokoro_pipeline.return_value = iter([
            (None, None, chunk1),
            (None, None, chunk2),
        ])
        result = tts_generator._generate_single_segment("Speaker 1", "Long text here.")
        assert len(result) == 24000


class TestGeneratePodcastAudio:
    def test_generates_files_for_each_segment(self, tts_generator, mock_kokoro_pipeline, tmp_path):
        fake_audio = np.zeros(24000, dtype=np.float32)
        mock_kokoro_pipeline.return_value = iter([(None, None, fake_audio)])

        with patch("src.podcast.text_to_speech.sf.write") as mock_write:
            with patch.object(tts_generator, "_generate_single_segment", return_value=fake_audio):
                output_files = tts_generator.generate_podcast_audio(
                    SAMPLE_PODCAST_SCRIPT,
                    output_dir=str(tmp_path),
                    combine_audio=False,
                )

        assert len(output_files) == 3

    def test_generates_combined_file_when_requested(self, tts_generator, tmp_path):
        fake_audio = np.zeros(24000, dtype=np.float32)

        with patch("src.podcast.text_to_speech.sf.write"):
            with patch.object(tts_generator, "_generate_single_segment", return_value=fake_audio):
                with patch.object(tts_generator, "_combine_audio_segments", return_value=str(tmp_path / "combined.wav")) as mock_combine:
                    output_files = tts_generator.generate_podcast_audio(
                        SAMPLE_PODCAST_SCRIPT,
                        output_dir=str(tmp_path),
                        combine_audio=True,
                    )

        mock_combine.assert_called_once()
        assert str(tmp_path / "combined.wav") in output_files

    def test_skips_failed_segments_without_raising(self, tts_generator, tmp_path):
        fake_audio = np.zeros(24000, dtype=np.float32)

        def side_effect(speaker, text):
            if speaker == "Speaker 2":
                raise RuntimeError("TTS failed")
            return fake_audio

        with patch("src.podcast.text_to_speech.sf.write"):
            with patch.object(tts_generator, "_generate_single_segment", side_effect=side_effect):
                output_files = tts_generator.generate_podcast_audio(
                    SAMPLE_PODCAST_SCRIPT,
                    output_dir=str(tmp_path),
                    combine_audio=False,
                )

        assert len(output_files) == 2


class TestCombineAudioSegments:
    def test_creates_combined_file(self, tts_generator, tmp_path):
        from src.podcast.text_to_speech import AudioSegment
        segments = [
            AudioSegment(speaker="Speaker 1", text="Hi.", audio_data=np.zeros(12000, dtype=np.float32), duration=0.5, file_path=""),
            AudioSegment(speaker="Speaker 2", text="Hello.", audio_data=np.ones(12000, dtype=np.float32), duration=0.5, file_path=""),
        ]
        with patch("src.podcast.text_to_speech.sf.write") as mock_write:
            result = tts_generator._combine_audio_segments(segments, str(tmp_path))
        assert "complete_podcast.wav" in result
        mock_write.assert_called_once()
