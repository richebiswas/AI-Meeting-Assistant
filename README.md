# 🎙️ AI Meeting Assistant & Video Agent

## 🎬 Live Demo & Video

- **Live App:** [Try the deployed Streamlit app](https://ai-meeting-assistant-djestw8bn3zjvpfwvspork.streamlit.app/)
- **Video Walkthrough:** [Watch on YouTube](https://youtu.be/muYl234no_E)

[![Watch the demo](https://img.youtube.com/vi/muYl234no_E/hqdefault.jpg)](https://youtu.be/muYl234no_E)

[![Python](https://img.shields.io/badge/Python-3.11%2B-blue.svg)](https://www.python.org/)
[![LangGraph](https://img.shields.io/badge/Orchestration-LangGraph%20%7C%20LangChain-green.svg)](https://langchain-ai.github.io/langgraph/)
[![Whisper](https://img.shields.io/badge/STT-OpenAI%20Whisper%20%7C%20Sarvam%20AI-orange.svg)](https://github.com/openai/whisper)
[![LLM](https://img.shields.io/badge/LLM-Gemini%203.6%20Flash%20%7C%20Groq-purple.svg)](https://groq.com/)
[![VectorDB](https://img.shields.io/badge/VectorDB-ChromaDB-red.svg)](https://www.trychroma.com/)
[![Database](https://img.shields.io/badge/Database-PostgreSQL%20%7C%20SQLAlchemy-336791.svg)](https://www.postgresql.org/)

An end-to-end AI meeting intelligence and retrieval platform that transforms YouTube videos and local audio/video recordings into **speaker-diarized transcripts**, **structured summaries**, **6-part meeting intelligence**, **LangGraph Agentic RAG Q&A with `[MM:SS]` citations**, and persistent **PostgreSQL meeting history**, backed by a **40-question evaluation harness**.

---

## 📌 Table of Contents

- [Live Demo & Video](#-live-demo--video)
- [Overview](#-overview)
- [Key Features](#-key-features)
- [System Architecture](#-system-architecture)
- [Agentic RAG Workflow](#-agentic-rag-workflow)
- [Project Structure](#-project-structure)
- [Tech Stack](#-tech-stack)
- [Prerequisites](#-prerequisites)
- [Installation & Setup](#-installation--setup)
- [Usage](#-usage)
- [Evaluation & Reliability Benchmarks](#-evaluation--reliability-benchmarks)
- [Roadmap](#-roadmap)
- [License](#-license)

---

## 🚀 Overview

Long meetings and technical recordings create hours of unstructured audio that are slow to review and easy to misremember. The **AI Meeting Assistant** automates the full lifecycle:
1. **Ingests & Standardizes Audio**: Downloads YouTube audio (`yt-dlp`) or loads local media (`mp3`, `mp4`, `m4a`, `wav`, `webm`), converts via FFmpeg/`pydub` to **16 kHz Mono WAV**, and slices into 10-minute chunks.
2. **Transcribes & Diarizes Speakers**: Routes English to local **OpenAI Whisper (`small`)** and Hinglish to **Sarvam AI (`saaras:v4`)**, attaching timestamps (`[MM:SS]`) and speaker labels (`Speaker 1`, `Speaker 2`, ...) via local acoustic clustering (or optional `pyannote.audio`), with full support for **speaker renaming**.
3. **Generates Structured Summaries & 6-Part Intelligence**: Uses **Gemini 3.6 Flash** (with Groq fallback) to produce a structured summary (`Meeting Summary`, `Key Discussion Points`, `Decisions`, and an `Action Items` table) plus 6 grounded extractors that never invent unmentioned owners or deadlines.
4. **Answers via LangGraph Agentic RAG**: Replaces single-shot semantic lookup with a cyclic **StateGraph** (`route_query → retrieve → grade_documents → rewrite_query → generate → verify_grounding`) that selects the right tool (ChromaDB `cosine` + reranker, PostgreSQL/SQLite structured intelligence, or cross-meeting search), retries weak queries, verifies grounding, cites `[MM:SS]` timestamps, and fast-refuses unrelated queries.
5. **Persists Meeting History**: Stores meetings, transcripts, speaker maps, structured intelligence, and Chroma embedding references in **PostgreSQL** via SQLAlchemy 2.0 (with automatic local SQLite fallback), supporting reopening past meetings and cross-meeting search.

---

## ✨ Key Features

- **Speaker Diarization & Renaming (`core/diarizer.py`)**:
  - Identifies distinct voices using MFCC + delta + spectral centroid + ZCR voice embeddings and cosine `AgglomerativeClustering` (plus optional `pyannote.audio`).
  - Lets users rename `Speaker 1`, `Speaker 2`, etc. to real names and updates both the database and ChromaDB vectors.
- **Structured Meeting Summarization (`core/summarize.py`)**:
  - Map-Reduce summarization with Pydantic validation outputting Narrative Summary, Key Discussion Points, Decisions, and Action Items (`Task | Owner | Deadline`).
- **6-Part Grounded Meeting Intelligence (`core/extractor.py`)**:
  - Dedicated concurrent extractors for **Key Points**, **Action Items**, **Deadlines**, **Decisions**, **Open Questions**, and **Follow-ups** with strict anti-hallucination rules (`"Not specified"` when omitted).
- **LangGraph Agentic RAG (`core/agentic_rag.py`, `core/rag_engine.py`, `core/vector_store.py`)**:
  - Stateful cyclic graph with intent routing (`unrelated`, `cross_meeting`, `structured_intelligence`, `speaker_specific`, `factual_transcript`), multi-tool execution (Chroma vector search + reranker, DB intelligence lookup, cross-meeting search), self-grading, bounded query rewriting (`max_retries=2`), grounding verification, `[MM:SS]` citations, and full `agent_trace` observability.
  - Configurable `chunk_size` & `chunk_overlap` preserving segment timestamps and speaker metadata (`meeting_id`, `speaker`, `start_sec`/`end_sec`).
- **PostgreSQL Meeting History & Cross-Meeting Search (`core/database.py`)**:
  - Reopen any saved meeting without re-transcribing, or search across all stored meetings using both SQL keyword matching and Chroma semantic search.
- **Evaluation & Reliability Suite (`eval/`)**:
  - 40-question dataset across standard, Hinglish, noisy, long (45-min), missing/ambiguous, and unrelated queries + 5 ASR WER pairs.

---

## 🏗️ System Architecture

```mermaid
flowchart TD
    A["Input: YouTube URL or Local Media"] --> B["utils/audio_processor.py"]
    B --> C["16 kHz Mono WAV (yt-dlp + FFmpeg)"]
    C --> D["10-Minute Chunks (pydub)"]
    D --> E["core/transcriber.py + core/diarizer.py"]

    subgraph STT_and_Diarization ["STT & Speaker Diarization"]
        E --> F["Whisper (small) - English"]
        E --> G["Sarvam AI (saaras:v4) - Hinglish"]
    end

    F --> H["Timestamped Diarized Segments"]
    G --> H

    H --> I["pipeline.py Orchestrator"]

    I --> J["core/summarize.py (Gemini 3.6 Flash)"]
    J --> K["Structured Summary & Action Table"]

    I --> L["core/extractor.py (Gemini 3.6 Flash)"]
    L --> M["6-Part Meeting Intelligence"]

    I --> N["core/vector_store.py (all-MiniLM-L6-v2)"]
    N --> O["ChromaDB (Cosine + Metadata)"]

    I --> R["core/database.py (PostgreSQL / SQLAlchemy)"]
    R --> S["Saved History & Cross-Meeting Search"]

    O --> P["core/agentic_rag.py (LangGraph StateGraph)"]
    R --> P
    P --> Q["Cited Answer + Agent Trace / Refusal"]
```

---

## 🤖 Agentic RAG Workflow

```mermaid
flowchart TD
    Start["User Question"] --> Route["route_query (Intent & Speaker Classifier)"]
    Route -->|"unrelated"| Refuse["refuse (No-Answer Fast Path)"]
    Route -->|"factual / speaker / structured / cross_meeting"| Retrieve["retrieve (Chroma + Reranker / DB Tool / Cross-Meeting)"]
    Retrieve --> Grade["grade_documents (Relevance & Missing-Detail Check)"]
    Grade -->|"relevant"| Generate["generate (Groq / Gemini with MM:SS Citations)"]
    Grade -->|"partial / irrelevant & retries left"| Rewrite["rewrite_query (Synonym Expansion / Relax Filter)"]
    Grade -->|"irrelevant & max retries"| Refuse
    Rewrite --> Retrieve
    Generate --> Verify["verify_grounding (Self-RAG Support Check)"]
    Verify -->|"unsupported & retries left"| Rewrite
    Verify -->|"grounded / refused"| Done["Final Answer + Citations + Agent Trace"]
    Refuse --> Done
```

---

## 📂 Project Structure

```text
Video Agent/
├── core/
│   ├── agentic_rag.py       # LangGraph cyclic Agentic RAG StateGraph & tools
│   ├── database.py          # SQLAlchemy 2.0 PostgreSQL/SQLite persistence & search
│   ├── diarizer.py          # Acoustic speaker diarization, timestamps & renaming
│   ├── extractor.py         # 6-part grounded meeting intelligence extractors
│   ├── rag_engine.py        # Reranker, citation formatter & RAG session factory
│   ├── summarize.py         # Map-Reduce structured summary & title generation
│   ├── transcriber.py       # Whisper & Sarvam AI structured transcription router
│   └── vector_store.py      # Segment-aware ChromaDB chunking & metadata filtering
├── utils/
│   └── audio_processor.py   # YouTube download, 16 kHz mono WAV conversion & chunking
├── eval/
│   ├── dataset.json         # 40-question eval benchmark + 5 ASR WER pairs
│   ├── metrics.py           # WER, Recall@K, Faithfulness, Citation Accuracy, Latency
│   ├── run_eval.py          # Offline & live evaluation runner
│   └── results/             # Latest JSON & Markdown evaluation reports
├── tests/
│   └── test_upgrades.py     # Unit & integration tests (diarization, RAG, DB, metrics)
├── .streamlit/
│   └── config.toml          # Streamlit upload limits & watcher configuration
├── docker-compose.yml       # PostgreSQL 16 service for local/prod persistence
├── pipeline.py              # Headless pipeline orchestrator & CLI
├── main.py                  # Streamlit dashboard UI
├── packages.txt             # System dependencies (ffmpeg)
├── requirements.txt         # Python dependencies
├── .env.example             # Environment variables template
└── README.md                # Project documentation
```

---

## 🛠️ Tech Stack

| Category | Tools & Libraries |
| :--- | :--- |
| **Language** | Python 3.11+ |
| **Orchestration** | LangGraph (`StateGraph`), LangChain Core / LCEL, Pydantic v2 |
| **Audio & Diarization** | FFmpeg, `pydub`, `yt-dlp`, `scipy`, `scikit-learn`, optional `pyannote.audio` |
| **Speech-to-Text** | OpenAI Whisper (`openai-whisper`), Sarvam AI (`sarvamai`) |
| **LLMs** | Google Gemini 3.6 Flash (`langchain-google-genai`), Groq (`langchain-groq`) |
| **Embeddings & Reranking** | HuggingFace `all-MiniLM-L6-v2`, `CrossEncoder` (`ms-marco-MiniLM-L-6-v2`) |
| **Vector & Relational DB** | ChromaDB (`langchain-chroma`), PostgreSQL + SQLAlchemy 2.0 (`psycopg2-binary`) |
| **UI & Testing** | Streamlit, `unittest`, custom `eval/` benchmark suite |

---

## 📋 Prerequisites

1. **Python 3.11+**
2. **FFmpeg** available in system `PATH` (`winget install Gyan.FFmpeg` / `brew install ffmpeg` / `apt install ffmpeg`)
3. **Docker Desktop** (optional, for running local PostgreSQL via `docker compose up -d`)
4. API keys for **Google Gemini** (`GOOGLE_API_KEY`), **Groq** (`GROQ_API_KEY`), and optionally **Sarvam AI** (`SARVAM_API_KEY` for Hinglish).

---

## ⚙️ Installation & Setup

1. **Clone the repository:**
   ```bash
   git clone https://github.com/richebiswas/AI-Meeting-Assistant.git
   cd AI-Meeting-Assistant
   ```

2. **Create and activate a virtual environment:**
   ```powershell
   python -m venv .venv
   .\.venv\Scripts\Activate.ps1
   ```

3. **Install dependencies:**
   ```bash
   pip install --upgrade pip
   pip install -r requirements.txt
   ```

4. **Start PostgreSQL (Optional — falls back to SQLite automatically if omitted):**
   ```bash
   docker compose up -d
   ```

5. **Configure Environment Variables:**
   Copy `.env.example` to `.env` and fill in your API keys and `DATABASE_URL`:
   ```bash
   cp .env.example .env
   ```

---

## 🖥️ Usage

### 1. Headless CLI Pipeline
```bash
python pipeline.py
```
Supports processing a new YouTube URL or local file, reopening saved meetings, searching across all meetings, renaming speakers, and querying via cited RAG chat (prefix `@Speaker 2:` to filter retrieval by speaker).

### 2. Streamlit Web Dashboard
```bash
streamlit run main.py
```
Provides tabs for **Summary**, **6-Part Meeting Intelligence**, **Diarized Transcript & Speaker Renaming**, **Agentic RAG Chat** (with expandable **Agent Trace** & **Source Citations**), **Saved Meetings Sidebar**, and **Cross-Meeting Search**.

### 3. Running Tests & Evaluation Suite
```bash
# Unit & integration tests
python -m unittest discover -s tests -v

# 40-question evaluation benchmark (compare Agentic vs Semantic RAG)
python -m eval.run_eval --engine agentic --mode offline --k 5
python -m eval.run_eval --engine semantic --mode offline --k 5
python -m eval.run_eval --engine agentic --mode live --k 5
```

---

## 📊 Evaluation & Reliability Benchmarks

### Offline A/B Comparison: Semantic RAG vs. LangGraph Agentic RAG
Evaluated identically on the 40-question dataset (`--mode offline --k 5`, `chunk_size=350`, `overlap=50`):

| Metric | Semantic RAG | **Agentic RAG** | Change |
| :--- | :---: | :---: | :---: |
| **Retrieval Recall@5 (Answerable)** | `100.00%` | **`100.00%`** | Maintained |
| **Answer Faithfulness (Overall)** | `95.00%` | **`97.50%`** | **+2.50%** |
| **Unanswerable Refusal Accuracy** | `85.71%` | **`92.86%`** | **+7.15%** |
| **Missing / Ambiguous Accuracy** | `71.43%` | **`85.71%`** | **+14.28%** |
| **Citation Accuracy (Overall)** | `95.00%` | **`97.50%`** | **+2.50%** |
| **Mean Query Latency** | `93.23 ms` | **`57.75 ms`** | **−38%** |
| **Unrelated Query Latency** | `151.96 ms` | **`2.04 ms`** | **−98.7%** |

### Live LLM Benchmark (Previous Semantic RAG Baseline)
Evaluated via `python -m eval.run_eval --mode live --k 5` (Groq `openai/gpt-oss-20b`, `all-MiniLM-L6-v2` embeddings, 40 questions + 5 ASR WER samples):

| Metric | Result | Notes |
| :--- | :---: | :--- |
| **Word Error Rate (WER)** | **9.66%** | Across clean, noisy, Hinglish, and long technical ASR samples |
| **Retrieval Recall@5** | **100.00%** | 26/26 answerable questions across standard, Hinglish, noisy, and 45-min meetings |
| **Citation Accuracy** | **97.50%** | 100% on standard, Hinglish, noisy, long, and unrelated; 85.71% on missing/ambiguous |
| **Unanswerable Refusal Accuracy** | **92.86%** | 100% refusal on unrelated queries (`24.92 ms` mean via pre-LLM gate); 85.71% on missing info |
| **Answer Faithfulness** | **87.07%** | Grounded token overlap + refusal correctness across all 40 questions |
| **Query Latency** | **3.53 s mean** | `2.41 s` P50 (`24.92 ms` on pre-LLM gated unrelated questions) |

---

## 🗺️ Roadmap

- [ ] **FastAPI Backend**: Expose `pipeline.py` and `core/*` as async REST & WebSocket endpoints.
- [ ] **HTML/CSS/JS Frontend**: Custom web UI decoupled from Streamlit.
- [ ] **Async Worker Queue**: Offload long transcriptions to Celery + Redis.
- [ ] **Hybrid BM25 + Vector RRF Search**: Add sparse lexical fusion alongside Cross-Encoder reranking.

---

## 📄 License

This project is open-source under the [MIT License](LICENSE).
