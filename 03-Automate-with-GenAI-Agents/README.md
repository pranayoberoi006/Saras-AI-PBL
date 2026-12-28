# AetherLens AI Studio

**Module 03 — Automate with GenAI & Agents**  
**Author:** Pranay Oberoi (`pranay.oberoi01@sarasai.org`)  
**Roll No:** `2410998563` | **Section:** `5B` | **Department:** CSE — Specialization in AI & Future Technologies (AIFT)  
**Program:** Saras AI Engineering Program (PBL External Evaluation)

---

## Overview

**AetherLens AI Studio** is a standalone AI-powered image search and non-destructive editing studio built with **Streamlit**. It runs **100% locally and on Streamlit Community Cloud** without requiring paid API keys by using its built-in deterministic vectorizer and PIL editing engine (while optionally supporting OpenAI/Gemini when keys are supplied).

This module also preserves the **OpenRouter / PydanticAI ReAct Web Research Agent** assignment notebook inside [`notebooks/`](notebooks/).

---

## Quick Start (Streamlit Cloud / Local)

```bash
cd 03-Automate-with-GenAI-Agents
pip install -r requirements.txt
streamlit run app.py
```

### Streamlit Community Cloud Settings
- **Main file path:** `03-Automate-with-GenAI-Agents/app.py`
- **Dependencies:** `03-Automate-with-GenAI-Agents/requirements.txt`
- **API Keys Required:** **None** (runs standalone with local deterministic embeddings & PIL filters)

---

## Key Features

- **Natural-Language Image Search:** Local deterministic vectorization + cosine similarity retrieval across your image library.
- **Non-Destructive Image Editing:** Darkroom-style filters, adjustments, presets, and version history powered by Pillow (`PIL`).
- **Multimodal Ingestion & Asset Management:** Upload images, inspect thumbnails, track versions, and manage metadata cleanly.
- **Agentic AI Research Notebook:** [`notebooks/Copy_of_Module5_Graded_Assignment_OpenRouter.ipynb`](notebooks/Copy_of_Module5_Graded_Assignment_OpenRouter.ipynb) implements a ReAct research workflow with PydanticAI + OpenRouter (`openai/gpt-4o-mini`) and 5 custom tools (`ddg_search`, `wiki_summary`, `fetch_page_clean`, `select_top_urls`, `save_logs`).

---

## Folder Structure

| Path | Description |
|---|---|
| [`app.py`](app.py) | Standalone Streamlit web application (**AetherLens AI Studio**). |
| [`server.py`](server.py) | Optional FastAPI backend server for decoupled frontend usage. |
| [`backend/`](backend/) | Config, storage manager, vector store, semantic search, editing engine, and prompts. |
| [`frontend/`](frontend/) | Static web UI (`index.html`, `css/style.css`, `js/app.js`). |
| [`assets/`](assets/) & [`data/`](data/) | Sample images, library storage, metadata, and vector index. |
| [`notebooks/`](notebooks/) | `Copy_of_Module5_Graded_Assignment_OpenRouter.ipynb` (OpenRouter / PydanticAI ReAct agent). |
| [`tests/`](tests/) | Automated unit tests. |
| [`.streamlit/`](.streamlit/) | Streamlit theme and configuration. |
| [`requirements.txt`](requirements.txt) | Python dependencies for Streamlit Cloud deployment. |
