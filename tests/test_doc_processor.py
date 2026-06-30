"""Tests for DocumentChunk and DocumentProcessor."""
import pytest
from pathlib import Path
from unittest.mock import MagicMock, patch, mock_open

from src.document_processing.doc_processor import DocumentChunk, DocumentProcessor


class TestDocumentChunk:
    def test_chunk_id_auto_generated_when_empty(self):
        chunk = DocumentChunk(
            content="Hello world",
            source_file="doc.pdf",
            source_type="pdf",
        )
        assert chunk.chunk_id != ""

    def test_chunk_id_format(self):
        chunk = DocumentChunk(
            content="Hello world",
            source_file="doc.pdf",
            source_type="pdf",
            chunk_index=3,
        )
        assert chunk.chunk_id.startswith("pdf_3_")

    def test_custom_chunk_id_preserved(self):
        chunk = DocumentChunk(
            content="Hello world",
            source_file="doc.pdf",
            source_type="pdf",
            chunk_id="custom_id_123",
        )
        assert chunk.chunk_id == "custom_id_123"

    def test_metadata_defaults_to_empty_dict(self):
        chunk = DocumentChunk(
            content="Hello",
            source_file="doc.txt",
            source_type="txt",
        )
        assert chunk.metadata == {}

    def test_get_citation_info_basic_fields(self, sample_chunk):
        citation = sample_chunk.get_citation_info()
        assert citation["source"] == "test_document.pdf"
        assert citation["type"] == "pdf"
        assert citation["chunk_id"] == sample_chunk.chunk_id
        assert citation["chunk_index"] == 0

    def test_get_citation_info_includes_page(self, sample_chunk):
        citation = sample_chunk.get_citation_info()
        assert citation["page"] == 1

    def test_get_citation_info_includes_char_range(self, sample_chunk):
        citation = sample_chunk.get_citation_info()
        assert "char_range" in citation
        assert citation["char_range"] == "0-48"

    def test_get_citation_info_no_page(self):
        chunk = DocumentChunk(
            content="Audio transcript",
            source_file="audio.mp3",
            source_type="audio",
            page_number=None,
        )
        citation = chunk.get_citation_info()
        assert "page" not in citation

    def test_get_citation_info_merges_metadata(self):
        chunk = DocumentChunk(
            content="Some text",
            source_file="doc.pdf",
            source_type="pdf",
            metadata={"total_pages": 5, "author": "Test Author"},
        )
        citation = chunk.get_citation_info()
        assert citation["total_pages"] == 5
        assert citation["author"] == "Test Author"

    def test_two_identical_chunks_same_id(self):
        kwargs = dict(content="same content", source_file="f.pdf", source_type="pdf", chunk_index=0)
        chunk_a = DocumentChunk(**kwargs)
        chunk_b = DocumentChunk(**kwargs)
        assert chunk_a.chunk_id == chunk_b.chunk_id

    def test_different_content_different_id(self):
        chunk_a = DocumentChunk(content="content A", source_file="f.pdf", source_type="pdf")
        chunk_b = DocumentChunk(content="content B", source_file="f.pdf", source_type="pdf")
        assert chunk_a.chunk_id != chunk_b.chunk_id


class TestDocumentProcessor:
    def test_default_chunk_size_and_overlap(self):
        processor = DocumentProcessor()
        assert processor.chunk_size == 1000
        assert processor.chunk_overlap == 200

    def test_custom_chunk_size_and_overlap(self):
        processor = DocumentProcessor(chunk_size=500, chunk_overlap=50)
        assert processor.chunk_size == 500
        assert processor.chunk_overlap == 50

    def test_process_document_file_not_found(self, tmp_path):
        processor = DocumentProcessor()
        with pytest.raises(FileNotFoundError):
            processor.process_document(str(tmp_path / "nonexistent.pdf"))

    def test_process_document_unsupported_format(self, tmp_path):
        unsupported = tmp_path / "file.docx"
        unsupported.write_text("content")
        processor = DocumentProcessor()
        with pytest.raises(ValueError, match="Unsupported file format"):
            processor.process_document(str(unsupported))

    def test_process_text_file_returns_chunks(self, tmp_path):
        txt_file = tmp_path / "sample.txt"
        txt_file.write_text("A" * 2500)
        processor = DocumentProcessor(chunk_size=1000, chunk_overlap=100)
        chunks = processor.process_document(str(txt_file))
        assert len(chunks) >= 2
        for chunk in chunks:
            assert isinstance(chunk, DocumentChunk)
            assert chunk.source_type == "txt"

    def test_process_text_file_chunk_content_correct(self, tmp_path):
        txt_file = tmp_path / "doc.txt"
        txt_file.write_text("Hello world. " * 100)
        processor = DocumentProcessor(chunk_size=500, chunk_overlap=50)
        chunks = processor.process_document(str(txt_file))
        assert all(chunk.content for chunk in chunks)
        assert all(len(chunk.content) <= 600 for chunk in chunks)

    def test_process_text_file_metadata_populated(self, tmp_path):
        txt_file = tmp_path / "meta.txt"
        txt_file.write_text("content for metadata test")
        processor = DocumentProcessor()
        chunks = processor.process_document(str(txt_file))
        assert chunks[0].metadata.get("file_size") is not None
        assert chunks[0].metadata.get("processed_at") is not None

    def test_process_markdown_file(self, tmp_path):
        md_file = tmp_path / "readme.md"
        md_file.write_text("# Title\n\nParagraph " * 50)
        processor = DocumentProcessor(chunk_size=300, chunk_overlap=30)
        chunks = processor.process_document(str(md_file))
        assert len(chunks) >= 1
        assert chunks[0].source_type == "txt"

    def test_process_pdf_file(self, tmp_path):
        processor = DocumentProcessor()
        mock_page = MagicMock()
        mock_page.get_text.return_value = "Page content. " * 100
        mock_page.rect.width = 612
        mock_page.rect.height = 792

        mock_doc = MagicMock()
        mock_doc.__len__.return_value = 2
        mock_doc.load_page.return_value = mock_page

        pdf_file = tmp_path / "test.pdf"
        pdf_file.write_bytes(b"%PDF-1.4")

        with patch("src.document_processing.doc_processor.pymupdf.open", return_value=mock_doc):
            chunks = processor.process_document(str(pdf_file))

        assert len(chunks) >= 1
        assert all(chunk.source_type == "pdf" for chunk in chunks)

    def test_process_pdf_skips_empty_pages(self, tmp_path):
        processor = DocumentProcessor()
        mock_page_empty = MagicMock()
        mock_page_empty.get_text.return_value = "   "
        mock_page_text = MagicMock()
        mock_page_text.get_text.return_value = "Real content. " * 50
        mock_page_text.rect.width = 612
        mock_page_text.rect.height = 792

        mock_doc = MagicMock()
        mock_doc.__len__.return_value = 2
        mock_doc.load_page.side_effect = [mock_page_empty, mock_page_text]

        pdf_file = tmp_path / "test.pdf"
        pdf_file.write_bytes(b"%PDF-1.4")

        with patch("src.document_processing.doc_processor.pymupdf.open", return_value=mock_doc):
            chunks = processor.process_document(str(pdf_file))

        assert all(chunk.content.strip() for chunk in chunks)

    def test_create_chunks_empty_text(self):
        processor = DocumentProcessor()
        chunks = processor._create_chunks_from_text("", "doc.txt", "txt")
        assert chunks == []

    def test_create_chunks_whitespace_only(self):
        processor = DocumentProcessor()
        chunks = processor._create_chunks_from_text("   \n\t  ", "doc.txt", "txt")
        assert chunks == []

    def test_create_chunks_short_text_single_chunk(self):
        processor = DocumentProcessor(chunk_size=1000, chunk_overlap=100)
        chunks = processor._create_chunks_from_text("Short text.", "doc.txt", "txt")
        assert len(chunks) == 1
        assert chunks[0].content == "Short text."

    def test_create_chunks_sentence_boundary_splitting(self):
        processor = DocumentProcessor(chunk_size=50, chunk_overlap=10)
        text = "First sentence. Second sentence. Third sentence. Fourth sentence. Fifth sentence."
        chunks = processor._create_chunks_from_text(text, "doc.txt", "txt")
        assert len(chunks) >= 2
        for chunk in chunks:
            assert chunk.content != ""

    def test_create_chunks_index_increments(self):
        processor = DocumentProcessor(chunk_size=30, chunk_overlap=5)
        text = "word " * 50
        chunks = processor._create_chunks_from_text(text, "doc.txt", "txt")
        for i, chunk in enumerate(chunks):
            assert chunk.chunk_index == i

    def test_batch_process_skips_failed_files(self, tmp_path):
        valid_file = tmp_path / "valid.txt"
        valid_file.write_text("Valid content. " * 50)
        processor = DocumentProcessor()
        chunks = processor.batch_process([
            str(tmp_path / "nonexistent.txt"),
            str(valid_file),
        ])
        assert len(chunks) >= 1
        assert all(chunk.source_file == "valid.txt" for chunk in chunks)

    def test_batch_process_all_valid(self, tmp_path):
        files = []
        for i in range(3):
            f = tmp_path / f"doc{i}.txt"
            f.write_text(f"Document {i} content. " * 30)
            files.append(str(f))
        processor = DocumentProcessor(chunk_size=200, chunk_overlap=20)
        chunks = processor.batch_process(files)
        assert len(chunks) > 0
