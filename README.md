# NLP Classification Pipeline

A two-stage document classification pipeline demonstrating production NLP engineering patterns.

## Architecture

```
Input parquet
     │
     ▼
┌─────────────────────────────┐
│  Stage 1: BertPrefilter     │  Fine-tuned DistilBERT — fast, cheap, no API cost
│                             │  Scores every row; routes negatives directly to output
└──────────────┬──────────────┘
               │ positives only
               ▼
┌─────────────────────────────┐
│  Stage 2: LLMExtractor      │  LLM structured extraction — expensive, positives only
│                             │  Outputs JSON: label, details[], summary
└──────────────┬──────────────┘
               │
               ▼
         output.parquet
```

The two-stage design minimises API cost: DistilBERT is fast and free (local GPU/CPU),
so only documents that pass the pre-filter ever reach the LLM.

### Hexagonal architecture (ports & adapters)

```
domain/ports/
├── llm_client.py        # abstract LLMClient
└── classifier_client.py # abstract ClassifierClient

infrastructure/
├── llm/openai_client.py       # OpenAI implementation
└── bert/distilbert_client.py  # HuggingFace implementation

application/use_cases/
├── base.py            # async LLM pipeline base
├── bert_prefilter.py  # Stage 1
└── llm_extractor.py   # Stage 2
```

Application code depends only on the abstract ports, never on concrete providers.
Swapping OpenAI for Anthropic, or DistilBERT for a different model, requires only a
new infrastructure implementation — no changes to the pipeline logic.

### Key engineering decisions

| Concern | Approach |
|---|---|
| Concurrency | `asyncio.as_completed` + `asyncio.Semaphore` to cap concurrent requests |
| Rate limiting | `AsyncLimiter` (token bucket) to stay within provider RPM limits |
| Retry / backoff | Exponential backoff capped at 30s + per-attempt jitter to spread retries across concurrent callers |
| Crash safety | Atomic checkpoint writes: write to `.tmp.<pid>` then `os.replace` to final path |
| Resumability | Each run loads prior checkpoints and skips already-processed rows |
| Error handling | Typed exception hierarchy; transient server errors leave rows PENDING for next run rather than marking them failed |
| Dependency injection | Frozen dataclass configs injected at construction — no globals, easy to test |
| ML isolation | `torch` / `transformers` are only imported inside `distilbert_client.py` |

## Setup

```bash
uv sync
uv sync --group bert   # only needed for Stage 1

# Generate synthetic input data (no external dataset required)
uv run python scripts/generate_sample_data.py

# Set required environment variables (never committed to this repo)
export OPENAI_API_KEY=sk-...
export SYSTEM_PROMPT="your task-specific system prompt"

# Run the full pipeline
uv run python main.py

# Or run stages individually
uv run python main.py --stage prefilter
uv run python main.py --stage extract
```

## Tests

Tests use in-memory fakes (`tests/fakes.py`) and never hit the network or
require torch, so the full suite runs with only the core dependencies:

```bash
uv run pytest
```
