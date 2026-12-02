# AI Business and Financial Resilience Assistant

Open-source **Pillar 2** reference implementation for the **OCHA–UNDP Connecting Business initiative (CBi)** (*Programme Document 2026–2029*).

The Assistant guides micro, small and medium-sized enterprises (MSMEs) in their own language through a structured **Business Continuity Plan** and a **13-week cash forecast**, delivered through trusted local Member Networks over WhatsApp, Telegram, or web chat (via **Chatwoot Community Edition**).

---

## Core Design & Responsible AI Safeguards

Following CBi's **reuse first, build last** principle and **Section 11 Responsible AI safeguards**:

1. **Application code owns the conversation (L3–L4):** A deterministic Python state machine (`LangGraph` + `Pydantic` validation) picks every next step. The language model is called only for bounded extraction, probing, template drafting, and translation.
2. **Code performs all financial arithmetic:** The language model extracts raw money strings (such as `'1.500,50 TL'`); deterministic locale-aware `Decimal` code parses figures and computes the 13-week normal and disrupted cash forecasts. Liquid cash on hand is kept strictly separate from undrawn credit lines and expected insurance payouts.
3. **Named people decide:** No operational action, warning dispatch, or financial commitment is ever authorized automatically. Execution pauses at `pending_human_approval` until a named human approver and network coordinator sign off.
4. **Hardcoded safety boundaries:** Autonomous evacuation routing, credit/loan/insurance eligibility decisions, and beneficiary profiling are blocked before model invocation. Urgent life-safety queries route immediately to official **112 / AFAD / civil protection** channels. Unsupported hazards are explicitly marked `not_assessed`, and expired feeds are marked `stale_warning`—never `safe`.
5. **Offline & paper resilience:** Completed plans export to standalone printable HTML/PDF packs with offline action cards and dual operational/financial recovery sign-off blocks.

---

## Repository Structure

```text
ai-resilience-assistant/
├── content/                        # Staff-editable YAML (no code deploy needed)
│   ├── questions/                  # Bilingual EN + TR intake prompts, probes & buttons
│   ├── action_cards/               # Pre-approved action card templates with template_id
│   └── hazards/                    # Official warning source registry & staleness rules
├── evals/
│   └── scenarios.yaml              # DPG scripted EN/TR benchmark & safety trap suite
├── src/resilience_assistant/
│   ├── schemas/                    # Typed Pydantic v2 models & safety enums
│   ├── cash/                       # Locale-aware parser & deterministic 13-week cash engine
│   ├── llm/                        # OpenAI-compatible & heuristic extractors + safety rails + JSONL audit
│   ├── workflow/                   # LangGraph L3-L4 state machine + Postgres checkpointer
│   ├── channels/                   # Chatwoot CE webhook adapter & printable HTML/Markdown exporter
│   ├── api/                        # FastAPI service + Human Approval Desk UI
│   └── eval_runner.py              # CLI scenario benchmark runner
├── tests/                          # Unit, accounting, safety, API & scenario tests
├── docker-compose.yml              # PostgreSQL 16 + Redis + Chatwoot CE (MIT) + Assistant
└── pyproject.toml
```

---

## Quick Start

### 1. Local Python setup & tests

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"

# Run unit, accounting, safety and API tests
pytest -v

# Run the published EN/TR scenario benchmark suite
resilience-eval
```

### 2. Run the FastAPI service locally

```bash
cp .env.example .env
uvicorn resilience_assistant.api.app:app --reload --port 8000
```

- **Health check:** `http://localhost:8000/health`
- **Human Reviewer Approval Desk:** `http://localhost:8000/approvals/ui`
- **Interactive OpenAPI docs:** `http://localhost:8000/docs`

To switch from the deterministic offline heuristic extractor to a live open-weight model (`Qwen`, `Llama`, `Gemma`, `Mistral`) via **Ollama**, **vLLM**, or a compliant managed OpenAI-compatible API:

```bash
export LLM_PROVIDER=openai_compatible
export LLM_BASE_URL=http://localhost:11434/v1
export LLM_MODEL_NAME=qwen2.5:14b
```

### 3. Full Docker Compose stack (PostgreSQL + Chatwoot CE + Assistant)

```bash
docker compose up --build
```

> **Licence hygiene note:** `docker-compose.yml` uses `chatwoot/chatwoot:latest-ce` (the MIT-licensed Community Edition core image) and excludes Chatwoot's proprietary enterprise directory.

---

## Licence

Released under the [MIT License](LICENSE) as an open-source digital public good.
