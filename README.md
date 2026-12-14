# EvalGate (`evalgate-rag`)

[![EvalGate CI](https://github.com/Muneeb21-hub/evalgate-rag/actions/workflows/eval.yml/badge.svg)](https://github.com/Muneeb21-hub/evalgate-rag/actions/workflows/eval.yml)

**LLM & RAG evaluation and observability harness** — golden datasets, retrieval and
citation-grounding metrics, a CI regression gate, and SQLite request tracing.
Pure Python 3.10+ standard library only (`0` third-party runtime dependencies).

EvalGate was built to evaluate and regression-gate **AI Lawyers Diary's** production
legal RAG pipeline (**Enterprise RAG 2.0**), while staying lightweight enough to run
offline in CI using a deterministic demo adapter.

- **Golden datasets** — versioned JSON/JSONL test cases with questions, optional
  retrieval filters, `expected_sources`, `expected_answer_contains` fragments, and
  `should_refuse` cases for out-of-corpus abstention checks.
- **RAG-first metrics** — Recall@5, MRR (scored over cases with ground-truth
  citations), citation accuracy (verifying inline citations against retrieved
  sources), answer-fragment coverage, refusal accuracy, latency P50/P95, and cost
  accounting.
- **CI regression gate** — compares every run against a committed baseline JSON and
  exits non-zero when retrieval quality, refusal accuracy, latency, or cost regresses
  beyond tolerance.
- **SQLite tracing & HTML reports** — logs every evaluated query to a local SQLite
  database and renders a self-contained HTML report with per-case failure notes.

---

## Connecting to AI Lawyers Diary (Enterprise RAG 2.0)

`AILawyersDiaryAdapter` in [evalgate/adapters.py](evalgate/adapters.py) connects
EvalGate directly to AI Lawyers Diary's production Pakistani case-law RAG engine:

- **Corpus & Indexing:** Contextual hybrid retrieval over **10,243 Pakistani court
  judgments** (**159,834 vectors**) using `gemini-embedding-2` (768-dim dense) +
  deterministic FNV-1a legal sparse vectors in Pinecone Serverless (`dotproduct`)
  fused via Reciprocal Rank Fusion (RRF) with Firestore BM25.
- **Reranking & Citator Filtering:** Cross-encoder reranking over top-20 RRF
  candidates via `bge-reranker-v2-m3` (deduplicated to top 5 judgments) with
  overruled-precedent exclusion (`status != "overruled"`).
- **Evidence Gate & Refusal Mapping:** Enforces the `0.28` rerank score threshold
  (`evaluateLocalEvidence`). When the pipeline abstains on local evidence
  (`fallback: true` or the local refusal phrase), `AILawyersDiaryAdapter` sets
  `refused=True` and `retrieved_sources=[]`.
- **Two Invocation Modes (Zero Production Code Changes):**
  1. **HTTP Callable mode (`EVALGATE_ALD_ENDPOINT`)** — calls the deployed
     `hybridCaseLawSearch` Firebase Callable endpoint (`POST {"data": ...}`).
  2. **Local Node Bridge mode (`EVALGATE_ALD_PROJECT_DIR`)** — spawns a persistent
     Node worker against the compiled `functions/lib/caseLaw/hybridSearch.js`
     (`executeHybridSearch`), injecting a `caseContext` nonce by default to bypass
     L2 Redis response caching and measure true retrieval + generation latency.
- **Token & Cost Accounting Note:** AI Lawyers Diary's `HybridSearchResponse`
  does not return Gemini `usageMetadata` in its response payload (it logs token
  usage server-side only). Accordingly, `AILawyersDiaryAdapter` faithfully records
  **latency only** and leaves `input_tokens=0`, `output_tokens=0`, and
  `cost_usd=$0.000000`.

---

## Benchmark Results

### Production Pipeline (`production-pipeline`)

Executed on **2026-12-15** against the live AI Lawyers Diary Enterprise RAG 2.0
engine (`executeHybridSearch`, L2 cache bypassed) using the sanitised 25-query
Golden Benchmark ([examples/legal_golden_real.json](examples/legal_golden_real.json)).
Full run artifact committed in [baseline.json](baseline.json).

```bash
EVALGATE_ALD_PROJECT_DIR=/path/to/ai_lawyers_diary \
  python -m evalgate run \
  --dataset examples/legal_golden_real.json \
  --adapter ai-lawyers-diary \
  --out report.html \
  --baseline baseline.json \
  --save-baseline
```

| Metric | Value (`2026-12-15`, `n=25`) | Prior Benchmark (`2026-11-15`, `v2`) | Notes |
|---|---|---|---|
| **Pass rate** | **84.0%** (21/25) | 88.0% (22/25) | EvalGate checks `expected_answer_contains` strictly against the generated answer (100% required), whereas the prior Node script checked answer+chunks with a `>= 0.66` cutoff (`Q17` scored `0.667` on answer-only) |
| **Recall@5** | **0.600** (60.0%) | 60.0% | Scored over the 5 exact-citation queries (`Q01`–`Q05`): `Q01`, `Q02`, `Q05` hit; `Q03` (`2005 SCMR 642`) & `Q04` (`2014 SCMR 1015`) missed |
| **MRR** | **0.600** | 0.600 | `Q01`, `Q02`, `Q05` retrieved at rank 1 (`[1.0, 1.0, 0.0, 0.0, 1.0]`) |
| **Citation accuracy** | **0.827** | — | Verifies inline `[Court, Citation, Year]` citations against retrieved source IDs |
| **Answer contains** | **0.970** | 97.0% | Mean fraction of expected doctrinal/statutory fragments in generated answers |
| **Refusal accuracy** | **0.960** (24/25) | 2/3 negative gate | Negative queries `Q23` & `Q24` triggered `fallback: true`; `Q25` cleared the `0.28` gate via top-5 real property citations (same 2/3 negative-gate pattern as `2026-11-15`) |
| **Latency P50** | **22,758.5 ms** (22.8 s) | 26,089 ms (26.1 s) | Live retrieval + `bge-reranker-v2-m3` + Gemini generation |
| **Latency P95** | **35,786.2 ms** (35.8 s) | 31,832 ms (31.8 s) | Higher tail variance on `Q12` (43.3 s) and `Q19` (35.8 s) |
| **Mean cost / query** | **$0.000000** | — | Pipeline response does not expose token usage (latency recorded only) |

### Demo Pipeline (`synthetic`)

Executed offline with the built-in `DemoRAGAdapter` over the 12 synthetic sample
cases ([examples/legal_golden.json](examples/legal_golden.json) — not real legal
authority). This is what runs in GitHub Actions CI with zero secrets.

```bash
python -m evalgate run \
  --dataset examples/legal_golden.json \
  --adapter demo \
  --out report.html \
  --json-out run.json \
  --baseline demo_baseline.json
```

| Metric | Value (`synthetic`, `n=12`) |
|---|---|
| **Pass rate** | 100.0% (12/12) |
| **Recall@5** | 1.000 |
| **MRR** | 1.000 |
| **Citation accuracy** | 1.000 |
| **Refusal accuracy** | 1.000 |
| **Latency P50 / P95** | 0.1 ms / 0.1 ms |
| **Mean cost / query** | $0.000000 |

---

## Quickstart

### 1. Offline Demo & Regression Gate (No API Keys Required)

```bash
git clone https://github.com/Muneeb21-hub/evalgate-rag.git
cd evalgate-rag

# Run the synthetic demo dataset and save a demo baseline
python -m evalgate run \
  --dataset examples/legal_golden.json \
  --adapter demo \
  --out report.html \
  --json-out run.json \
  --baseline demo_baseline.json

# Gate a run against the saved baseline (0 = pass, 1 = regression, 2 = error)
python -m evalgate gate --report run.json --baseline demo_baseline.json

# Inspect recent SQLite traces
python -m evalgate traces --limit 20
```

Optionally install the console script (`pip install -e .`) to invoke `evalgate`
directly.

### 2. Running Against AI Lawyers Diary (Real Pipeline)

Copy `.env.example` and configure **either** your deployed Firebase Callable
endpoint **or** your local `ai_lawyers_diary` checkout path (never commit `.env`):

```bash
cp .env.example .env
```

**Option A — Local Node Bridge (direct `executeHybridSearch`):**

```bash
export EVALGATE_ALD_PROJECT_DIR=/path/to/ai_lawyers_diary
python -m evalgate run \
  --dataset examples/legal_golden_real.json \
  --adapter ai-lawyers-diary \
  --out report.html \
  --json-out run.json \
  --baseline baseline.json
```

**Option B — Deployed Firebase Callable Endpoint (`hybridCaseLawSearch`):**

```bash
export EVALGATE_ALD_ENDPOINT=https://us-central1-your-project.cloudfunctions.net/hybridCaseLawSearch
export EVALGATE_ALD_AUTH_TOKEN=<firebase-id-token>
python -m evalgate run \
  --dataset examples/legal_golden_real.json \
  --adapter ai-lawyers-diary \
  --out report.html \
  --json-out run.json \
  --baseline baseline.json
```

---

## Architecture

```text
evalgate/
  schemas.py    EvalCase (with optional filters), AdapterResponse, CaseResult, RunReport
  dataset.py    JSON + JSONL golden-dataset loader and validator
  metrics.py    Pure functions: Recall@K, MRR, citation & refusal accuracy, percentiles, cost
  adapters.py   Adapter base + DemoRAGAdapter, HTTPAdapter, AILawyersDiaryAdapter, stubs
  runner.py     Executes cases, extracts [id] & [Court, Citation, Year] citations, scores runs
  tracing.py    SQLite trace store + example price table
  gate.py       Baseline save/load, regression comparison, CI verdict
  report.py     Self-contained HTML report (inline CSS)
  cli.py        CLI: run / gate / traces
examples/
  legal_golden.json        12 synthetic demo cases (incl. 3 refusal cases)
  legal_golden_real.json   25 sanitised Pakistani case-law benchmark cases (incl. 3 refusal cases)
baseline.json              Committed production-pipeline baseline (2026-12-15, n=25)
tests/                     48 unit tests (metrics, dataset, gate, runner, mocked ALD adapter)
.github/workflows/eval.yml CI: 48 unit tests + offline demo eval + regression gate
```

---

## Adding Your Own Adapter

Subclass `Adapter` (and optionally override `answer_case` if your pipeline supports
metadata `filters`):

```python
from evalgate.adapters import Adapter
from evalgate.schemas import AdapterResponse

class MyRAGAdapter(Adapter):
    name = "my-rag"
    model = "gemini-2.5-flash"

    def answer(self, question: str) -> AdapterResponse:
        chunks = my_retriever.search(question)
        if not chunks or chunks[0].score < 0.28:
            return AdapterResponse(
                answer="I don't have enough evidence to answer that.",
                retrieved_sources=[],
                refused=True,
            )
        answer, usage = my_llm.generate(question, chunks)
        return AdapterResponse(
            answer=answer,
            retrieved_sources=[c.id for c in chunks],
            refused=False,
            input_tokens=usage.input_tokens,
            output_tokens=usage.output_tokens,
        )
```

---

## Regression Gate Tolerances

Default thresholds (configurable via CLI flags or `GateThresholds`):

| Check | Tolerance |
|---|---|
| MRR drop | `> 0.02` fails |
| Recall@5 drop | `> 0.02` fails |
| Refusal accuracy drop | any drop fails |
| P95 latency rise | `> 25%` fails (ignored below 50 ms floor) |
| Mean cost rise | `> 25%` fails |

---

## Roadmap

- LLM-as-judge faithfulness / answer-relevance scoring adapter
- Per-tag metric breakdowns in CLI and HTML reports (`exact-citation` vs `doctrinal` vs `refusal`)
- Concurrent / async dataset runner for faster multi-query sweeps
- Token usage passthrough once `HybridSearchResponse` exposes Gemini `usageMetadata`
- OpenTelemetry trace exporter

---

## License

MIT — see [LICENSE](LICENSE). Built by **Muneeb ur Rehman**.
