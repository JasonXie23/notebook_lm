# NotebookLM: Understand Anything

A NotebookLM-style RAG application for asking grounded questions over personal knowledge sources. Users can upload PDFs, Markdown files, text files, and audio files, or import websites and YouTube videos. The system extracts content, chunks it, creates embeddings, stores vectors in Milvus Lite, retrieves relevant context, and generates cited answers with OpenAI. It also includes an AI Studio feature for generating podcast scripts and audio from uploaded sources.

> Keywords: RAG, Vector Database, Milvus Lite, FastEmbed, OpenAI, Streamlit, Audio Transcription, Web Scraping, Citation-grounßded QA

## Highlights

- **Multi-source ingestion**: Supports PDF, TXT, Markdown, websites, YouTube videos, audio files, and pasted text.
- **End-to-end RAG pipeline**: Document parsing -> chunking -> embedding -> Milvus Lite retrieval -> OpenAI response generation.
- **Citation-grounded answers**: Generated answers include citation markers with source files, page numbers, and original text snippets.
- **AI Studio workflow**: Generates two-speaker podcast scripts from source material and can synthesize podcast audio with Kokoro TTS.
- **Modular architecture**: Document processing, embeddings, vector storage, generation, memory, audio, web scraping, and podcast modules are separated for easier testing and extension.

## Tech Stack

| Area | Technology |
| --- | --- |
| Web UI | Streamlit |
| LLM Generation | OpenAI API |
| Embeddings | FastEmbed `BAAI/bge-small-en-v1.5` |
| Vector Database | Milvus Lite / PyMilvus |
| Document Parsing | PyMuPDF |
| Web Scraping | Firecrawl |
| Audio / YouTube Transcription | AssemblyAI, yt-dlp |
| Podcast Audio | Kokoro TTS, soundfile |
| Conversation Memory | Zep Cloud |
| Dependency Management | uv |

## Architecture

```mermaid
flowchart LR
    A[PDF / TXT / MD / Audio / Web / YouTube] --> B[Content Extraction]
    B --> C[Chunking + Metadata]
    C --> D[FastEmbed Embeddings]
    D --> E[Milvus Lite Vector Store]
    F[User Question] --> G[Query Embedding]
    G --> E
    E --> H[Top-K Context + Citations]
    H --> I[OpenAI RAG Generator]
    I --> J[Answer with Sources]
    E --> K[Podcast Script + TTS]
```

## Project Structure

```text
notebook_lm/
|-- app.py                         # Streamlit entry point
|-- pyproject.toml                 # Dependencies and Python version
|-- data/                          # Sample data
|-- src/
|   |-- document_processing/        # PDF / TXT / MD parsing and chunking
|   |-- embeddings/                 # Embedding generation
|   |-- vector_database/            # Milvus Lite vector database wrapper
|   |-- generation/                 # RAG answer generation with citations
|   |-- audio_processing/           # Audio and YouTube transcription
|   |-- web_scraping/               # Website content extraction
|   |-- podcast/                    # Podcast script and TTS generation
|   `-- memory/                     # Zep conversation memory layer
`-- tests/                          # Unit tests
```

## Getting Started From Scratch

Requirements: Python 3.12+.

### 1. Clone the repository

```bash
git clone <your-repo-url>
cd notebook_lm
```

### 2. Install uv

If `uv` is not installed:

```bash
curl -LsSf https://astral.sh/uv/install.sh | sh
```

### 3. Install dependencies

```bash
uv sync
```

On the first run, FastEmbed and Kokoro may download model files. Make sure your network is available.

### 4. Configure environment variables

Create a `.env` file in the project root:

```bash
OPENAI_API_KEY=your_openai_api_key

# Optional: enable audio and YouTube transcription
ASSEMBLYAI_API_KEY=your_assemblyai_api_key

# Optional: enable website scraping
FIRECRAWL_API_KEY=your_firecrawl_api_key

# Optional: enable long-term conversation memory
ZEP_API_KEY=your_zep_api_key
```

Notes:

- `OPENAI_API_KEY` is required for RAG answers and podcast script generation.
- Without `ASSEMBLYAI_API_KEY`, audio and YouTube transcription are disabled.
- Without `FIRECRAWL_API_KEY`, website scraping is disabled.
- Without `ZEP_API_KEY`, the app still runs, but long-term conversation memory is disabled.

### 5. Start the app

```bash
uv run streamlit run app.py
```

Open the local URL shown by Streamlit, usually:

```text
http://localhost:8501
```

### 6. Basic workflow

1. Open **Add Sources** and upload a PDF, TXT, Markdown, or audio file, or import a website, YouTube video, or pasted text.
2. The app extracts content, creates chunks, generates embeddings, and stores them in Milvus Lite.
3. Open **Chat** and ask questions about your sources.
4. Inspect citation markers to verify the original source snippets behind each answer.
5. Open **Studio** to generate a podcast script and audio from a selected source.

## Optional System Dependency

For YouTube video processing, FFmpeg is recommended:

```bash
brew install ffmpeg
```

## Run Tests

```bash
uv run --with pytest pytest
```

## Why This Project Matters

This project demonstrates the full lifecycle of a knowledge-based AI application: source ingestion, document processing, vector indexing, retrieval-augmented generation, citation-backed responses, frontend interaction, and multimodal extensions. Compared with a simple LLM API demo, it is closer to a real private knowledge-base assistant and is designed to showcase practical AI engineering, modular system design, and product-oriented implementation.
