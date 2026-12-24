# 03 — Automate with GenAI & Agents

This module brings together two projects covering **agentic AI workflows (PydanticAI + OpenRouter)** and **AI-powered multimodal search and editing (Lightbench)**.

---

## Folder Contents

| Path | Description |
|---|---|
| [`Copy_of_Module5_Graded_Assignment_OpenRouter.ipynb`](Copy_of_Module5_Graded_Assignment_OpenRouter.ipynb) | Module 5 Graded Assignment: ReAct-style web research agent built with **PydanticAI** and **OpenRouter** (`openai/gpt-4o-mini`). |
| [`ai-image-editor/`](ai-image-editor/) | Extracted Week 3 project (**Lightbench**): AI-powered image search, captioning, embeddings, vector store, and natural-language image editing web app. |
| [`1794806594-1792692592-ai-image-editor-week3.zip`](1794806594-1792692592-ai-image-editor-week3.zip) | Source archive of `ai-image-editor/`. |

---

## 1. OpenRouter / PydanticAI ReAct Research Agent

### Objective
A conversational **ReAct-style AI Agent** powered by **PydanticAI** and **OpenRouter** (`https://openrouter.ai/api/v1`) that autonomously plans searches, gathers authoritative sources, fetches and cleans web pages, and synthesizes a **5–8 paragraph source-cited research brief** with inline numeric citations (`[1]`, `[2]`, …), short direct quotes (≤ 10 words each), and a structured `References` section.

### Model & API Configuration
- **Provider:** OpenRouter (OpenAI-compatible endpoint)
- **Base URL:** `https://openrouter.ai/api/v1`
- **Model:** `openai/gpt-4o-mini`
- **Authentication:** `OPENROUTER_API_KEY` read securely via environment variable or `getpass()` (never hard-coded)
- **PydanticAI Integration:** `OpenAIModel(..., provider=OpenAIProvider(api_key=..., base_url=...))` exposed as `OPENROUTER_MODEL_INSTANCE`.

### ReAct Workflow Architecture

```text
User Topic
   ↓
PydanticAI ReAct Agent (OpenRouter: openai/gpt-4o-mini)
   ├── ddg_search(query, max_results=10)         → DuckDuckGo web search
   ├── wiki_summary(title_or_query, sentences=3) → Wikipedia REST summary
   ├── select_top_urls(results, k=5)             → Unique-domain URL ranking
   ├── fetch_page_clean(url)                     → HTML fetch & boilerplate stripping
   └── save_logs(payload, path)                  → Persist JSON tool/research logs
   ↓
Multi-turn Memory (result.new_messages() → message_history)
   ↓
Synthesis & Structured Artifacts
   ├── artifacts/brief.md       (5–8 paragraphs, [n] citations, ≥2 quotes, References)
   ├── artifacts/report.json    (topic, messages, search_results, selected_urls, snippets, draft)
   └── artifacts/scorecard.json (unique domains ≥3, quotes ≥2, has_references, logs verified)
```

### The 5 Custom Research Tools

| Tool | Signature | Responsibility |
|---|---|---|
| `ddg_search` | `(query: str, max_results: int = 10) -> List[Dict]` | Searches DuckDuckGo using `DDGS` and returns structured `{title, url, snippet}` records with graceful offline handling. |
| `wiki_summary` | `(title_or_query: str, sentences: int = 3) -> Dict[str, str]` | Queries Wikipedia for concise factual summaries returning `{title, url, summary}`. |
| `fetch_page_clean` | `(url: str) -> Dict[str, str]` | Fetches target HTML via `requests`, strips boilerplate (`script`, `style`, `nav`, `footer`, `header`, `aside`) via BeautifulSoup, and returns up to 4,000 characters of clean text. |
| `select_top_urls` | `(results: List[Dict], k: int = 5) -> List[str]` | Applies a two-pass domain-diversity ranking algorithm to maximize unique domains before filling remaining slots up to `k`. |
| `save_logs` | `(payload: Dict[str, Any], path: str) -> str` | Serializes tool execution logs, selected URLs, and research outputs as UTF-8 JSON under `artifacts/`. |

### Environment Setup
```bash
pip install "pydantic-ai-slim[openai]" duckduckgo-search requests beautifulsoup4 tqdm python-dotenv ddgs
```

---

## 2. Lightbench — AI Image Search & Editor (`ai-image-editor/`)

See [`ai-image-editor/README.md`](ai-image-editor/README.md) for full documentation.

### Key Capabilities
- **Natural-language image search:** Caption → Embed → Vector Store → Cosine-similarity retrieval.
- **Interactive & prompt-based editing:** Adjust images with sliders, buttons, or plain-English instructions while retaining non-destructive version history (`v1.png`, `v2.png`, …, `meta.json`).
- **Modular AI stack:**
  - *Default (offline, fast):* heuristic scene captioning, hashing + concept lexicon embeddings, JSON + NumPy vector store.
  - *Optional upgrades:* BLIP neural captioning, Sentence-BERT semantic embeddings, FAISS / Chroma vector stores.

### Quick Start
```bash
cd ai-image-editor
pip install -r requirements.txt
python scripts/seed_demo.py
python run.py   # http://127.0.0.1:5000
```

Run the test suite (24 unit tests):
```bash
python -m unittest discover -s tests -v
```
