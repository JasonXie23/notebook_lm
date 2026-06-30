"""Tests for WebScraper and WebPageData."""
import pytest
from unittest.mock import MagicMock, patch
from datetime import datetime

from src.web_scraping.web_scraper import WebScraper, WebPageData
from src.document_processing.doc_processor import DocumentChunk


def make_firecrawl_result(content="Sample markdown content. " * 50, title="Test Page"):
    result = MagicMock()
    result.markdown = content
    result.metadata_dict = {
        "title": title,
        "description": "A test page",
        "keywords": ["test"],
        "language": "en",
    }
    return result


@pytest.fixture
def mock_firecrawl_app():
    app = MagicMock()
    app.scrape.return_value = make_firecrawl_result()
    return app


@pytest.fixture
def scraper(mock_firecrawl_app):
    with patch("src.web_scraping.web_scraper.Firecrawl", return_value=mock_firecrawl_app):
        return WebScraper(api_key="test-key")


class TestWebPageData:
    def test_successful_page(self):
        page = WebPageData(url="https://example.com", title="Example", content="Hello", metadata={}, success=True)
        assert page.success is True
        assert page.error is None

    def test_failed_page(self):
        page = WebPageData(url="https://example.com", title="Error", content="", metadata={}, success=False, error="timeout")
        assert page.success is False
        assert page.error == "timeout"


class TestWebScraperValidation:
    def test_is_valid_url_valid(self, scraper):
        assert scraper._is_valid_url("https://example.com/page") is True

    def test_is_valid_url_http(self, scraper):
        assert scraper._is_valid_url("http://example.com") is True

    def test_is_valid_url_no_scheme(self, scraper):
        assert scraper._is_valid_url("example.com/page") is False

    def test_is_valid_url_empty(self, scraper):
        assert scraper._is_valid_url("") is False

    def test_is_valid_url_no_netloc(self, scraper):
        assert scraper._is_valid_url("https://") is False

    def test_scrape_url_invalid_raises(self, scraper):
        with pytest.raises(ValueError, match="Invalid URL format"):
            scraper.scrape_url("not-a-url")


class TestWebScraperScraping:
    def test_scrape_url_returns_chunks(self, scraper, mock_firecrawl_app):
        chunks = scraper.scrape_url("https://example.com")
        assert len(chunks) >= 1
        assert all(isinstance(c, DocumentChunk) for c in chunks)

    def test_scrape_url_source_type_is_web(self, scraper, mock_firecrawl_app):
        chunks = scraper.scrape_url("https://example.com")
        assert all(c.source_type == "web" for c in chunks)

    def test_scrape_url_chunk_metadata_has_url(self, scraper, mock_firecrawl_app):
        chunks = scraper.scrape_url("https://example.com")
        for chunk in chunks:
            assert chunk.metadata.get("original_url") == "https://example.com"

    def test_scrape_url_chunk_metadata_has_domain(self, scraper, mock_firecrawl_app):
        chunks = scraper.scrape_url("https://example.com/page")
        for chunk in chunks:
            assert chunk.metadata.get("domain") == "example.com"

    def test_scrape_url_raises_on_firecrawl_error(self, scraper, mock_firecrawl_app):
        mock_firecrawl_app.scrape.side_effect = Exception("Firecrawl error")
        with pytest.raises(Exception, match="Firecrawl error"):
            scraper.scrape_url("https://example.com")

    def test_scrape_url_empty_content_returns_empty_list(self, scraper, mock_firecrawl_app):
        mock_firecrawl_app.scrape.return_value = make_firecrawl_result(content="")
        chunks = scraper.scrape_url("https://example.com")
        assert chunks == []

    def test_scrape_url_respects_chunk_size(self, scraper, mock_firecrawl_app):
        mock_firecrawl_app.scrape.return_value = make_firecrawl_result(content="A" * 3000)
        chunks = scraper.scrape_url("https://example.com", chunk_size=500, chunk_overlap=50)
        assert len(chunks) >= 4


class TestWebScraperBatch:
    def test_batch_scrape_returns_list_of_lists(self, scraper, mock_firecrawl_app):
        urls = ["https://a.com", "https://b.com"]
        results = scraper.batch_scrape_urls(urls)
        assert len(results) == 2
        assert all(isinstance(r, list) for r in results)

    def test_batch_scrape_failed_url_returns_empty_list(self, scraper, mock_firecrawl_app):
        mock_firecrawl_app.scrape.side_effect = [
            make_firecrawl_result(),
            Exception("Error"),
        ]
        results = scraper.batch_scrape_urls(["https://ok.com", "https://fail.com"])
        assert len(results[0]) > 0
        assert results[1] == []


class TestWebScraperProcessResult:
    def test_process_result_creates_web_page_data(self, scraper):
        firecrawl_result = make_firecrawl_result(content="Hello world content.", title="My Page")
        page_data = scraper._process_firecrawl_result(firecrawl_result, "https://example.com")
        assert page_data.success is True
        assert page_data.title == "My Page"
        assert page_data.content == "Hello world content."

    def test_process_result_on_exception_returns_failed_page(self, scraper):
        broken_result = MagicMock()
        # Accessing .markdown raises, triggering the except branch
        type(broken_result).markdown = property(lambda self: (_ for _ in ()).throw(Exception("parse error")))
        page_data = scraper._process_firecrawl_result(broken_result, "https://example.com")
        assert page_data.success is False
        assert page_data.error is not None
