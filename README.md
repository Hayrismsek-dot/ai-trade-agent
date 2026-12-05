# Cross-Border Trade & Logistics AI Agent (v5.1)

An end-to-end **Applied AI Engineering** microservice and bilingual web application built with **FastAPI**, **ChromaDB**, and **Google Gemini SDK**. Designed to automate cross-border commodity quoting, freight/customs compliance retrieval, deterministic vehicle capacity math, and localized Arabic/English buyer offer generation.

## Key Features & AI Architecture

1. **Retrieval-Augmented Generation (RAG):**
   - Embeds proprietary logistics, customs, and compliance rules (`rules.txt`) using `gemini-embedding-001` into an in-memory **ChromaDB** vector store.
   - Dynamically retrieves route-specific freight rates and trade regulations (e.g., Mersin – Cilvegözü / Bab al-Hava – Aleppo / Damascus corridors).
2. **Agentic Tool Calling (Deterministic Execution):**
   - `calculate_unit_logistics`: Offloads unit-specific capacity math (**45 m³/truck** for timber, **25 tons/truck** for pulses/construction, **24 tons/truck** for oils) and freight inclusion/exclusion logic to Python functions, eliminating LLM arithmetic hallucinations.
   - `save_quote_to_ledger`: Autonomously logs finalized deals with timestamps and total deal values into a persistent JSON ledger (`quotes_ledger.json`).
3. **Strict Structured Outputs & Model Resilience:**
   - Enforces type-safe JSON schemas (`TradeQuote` via Pydantic) containing locked pricing breakdowns, bilingual trade glossaries, field risk warnings, and side-by-side **Arabic** & **English** buyer offers.
   - Implements automatic model fallback (`gemini-3.5-flash` -> `gemini-3.5-flash-lite`) to handle transient `503` spikes and rate limits gracefully.
4. **Bilingual Web Interface (EN / TR):**
   - Built-in responsive web UI (`/`) with dropdown controls for product categories, delivery Incoterms/destinations, freight status (included vs. excluded), customs responsibility (Buyer vs. DDP), and one-click clipboard copy for Arabic and English quotes.

## Tech Stack

- **Backend & UI:** Python, FastAPI, HTML5/CSS3/Vanilla JS
- **AI & Orchestration:** Google GenAI SDK (`gemini-3.5-flash`, `gemini-3.5-flash-lite`, `gemini-embedding-001`)
- **Vector Database:** ChromaDB
- **Validation:** Pydantic

## Quickstart

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Configure API key
export GEMINI_API_KEY="your_api_key_here"

# 3. Run the server
uvicorn main:app --reload --port 8000