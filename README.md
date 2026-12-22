# EvalGate (`evalgate-rag`)

[![EvalGate CI](https://github.com/Muneeb21-hub/evalgate-rag/actions/workflows/eval.yml/badge.svg)](https://github.com/Muneeb21-hub/evalgate-rag/actions/workflows/eval.yml)

**LLM, RAG & agent evaluation and observability harness** — golden datasets, retrieval and
citation-grounding metrics, hierarchical agent traces (`Trace` / `Span` / `ToolCall`),
trajectory & tool-call scorers, calibrated LLM-as-judge interface, online-eval sampling,
CI regression & cost/latency budget gates, SQLite tracing, and HTML/Markdown reports.
Pure Python 3.10+ standard library only (`0` third-party runtime dependencies).

EvalGate was built to evaluate and regression-gate **AI Lawyers Diary's** production
legal RAG pipeline (**Enterprise RAG 2.0**) and extended in **v0.2.0** for agent
evaluation and observability, while staying lightweight enough to run offline in CI
using deterministic demo/fake components.

- **Golden datasets** — versioned JSON/JSONL test cases with questions, optional
  retrieval filters, `expected_sources`, `expected_answer_contains` fragments, and
  `should_refuse` cases for out-of-corpus abstention checks.
- **RAG-first metrics** — Recall@5, MRR (scored over cases with ground-truth
  citations), citation accuracy (verifying inline citations against retrieved
  sources), answer-fragment coverage, refusal accuracy, latency P50/P95, and cost
  accounting.
- **Agent trace model & JSONL ingestion** — validated `Trace` → `Span` → `ToolCall`
  hierarchy with cycle/orphan checks, derived token/cost/latency totals, streaming
  line-numbered JSONL ingestion, and SQLite persistence (`agent_traces`).
- **Trajectory & tool-call scorers** — tool selection P/R/F1, sequence match
  (`lcs`, `in_order`, `exact`), argument accuracy, tool call success rate, error
  recovery rate, redundant call rate, step efficiency, and forbidden tool checks.
- **Judge interface & calibration** — `Judge` ABC with deterministic `FakeJudge` and
  `CallableJudge` (no live API calls in tests/CI), Cohen's κ, linear/quadratic
  weighted κ, confusion matrices, A/B swap position-bias checks, and verbosity-bias
  correlation checks.
- **Online-eval sampling & CI budget gates** — priority-retaining `OnlineSampler`
  (`error` > `high_latency` > `high_cost` > `random`) with seeded reservoir capping
  and stream-order-invariant SHA-256 hash mode, plus relative regression and absolute
  cost/latency budget gating.
- **SQLite tracing & HTML/Markdown reports** — logs RAG and agent traces to a local
  SQLite database and renders self-contained HTML reports (inline CSS) and
  GitHub-Flavored Markdown reports.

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
authority). This runs in GitHub Actions CI with zero secrets.

```bash
python -m evalgate run \
  --dataset examples/legal_golden.json \
  --adapter demo \
  --out report.html \
  --md-out report.md \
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

## Agent Evaluation & Observability (v2)

EvalGate v0.2.0 adds offline-first agent evaluation built on the same zero-dependency
Python core.

### Synthetic Agent-Trace Demo (`synthetic`)

Executed offline over 4 **synthetic** traces
([examples/agent_traces_synthetic.jsonl](examples/agent_traces_synthetic.jsonl),
paired with [examples/agent_expectations_synthetic.json](examples/agent_expectations_synthetic.json)
— illustrative demo data only, not production traffic or real users). This runs in
GitHub Actions CI with zero secrets.

```bash
python -m evalgate eval-traces \
  --traces examples/agent_traces_synthetic.jsonl \
  --expectations examples/agent_expectations_synthetic.json \
  --json-out agent_run.json \
  --out agent_report.html \
  --md-out agent_report.md \
  --baseline agent_demo_baseline.json \
  --save-baseline \
  --max-p95-latency-ms 1000 \
  --max-total-cost-usd 0.01
```

| Metric | Value (`synthetic`, `n=4`) | Notes |
|---|---|---|
| **Pass rate** | **75.0%** (3/4) | `syn-trace-001`, `syn-trace-002`, `syn-trace-004` pass; `syn-trace-003` fails (status `error`) |
| **Task completed** | **75.0%** | Fraction of traces with `status == "ok"` |
| **Tool precision** | **0.875** | `syn-trace-002` retries `lookup_statute` once (`[1.0, 0.5, 1.0, 1.0]`) |
| **Tool recall** | **1.000** | All expected tools invoked across the 4 synthetic traces |
| **Tool recovery rate** | **0.750** | `syn-trace-002` recovers after timeout; `syn-trace-003` does not recover |
| **Redundant call rate** | **0.000** | Retrying a failed call is not counted as redundant |
| **Latency P50 / P95** | **210.0 ms / 780.0 ms** | Sorted synthetic latencies: `[95.0, 210.0, 420.0, 780.0]` ms |
| **Total cost** | **$0.000800** | Recorded synthetic span costs (`$0.0005 + $0.0002 + $0.0 + $0.0001`) |

### LLM-as-Judge Interface & Calibration

[evalgate/judge.py](evalgate/judge.py) provides:

- `Judge` ABC with `evaluate()`, default pointwise `compare()`, and rubric-validated `evaluate_batch()`.
- Deterministic `FakeJudge` and pluggable `CallableJudge` (no live API or HTTP judge calls are bundled or executed in tests/CI).
- Calibration vs human labels: `agreement_rate()`, `confusion_matrix()`, `cohens_kappa()`, `weighted_cohens_kappa()` (`"linear"` / `"quadratic"`), `interpret_kappa()` (Landis & Koch bands), and `calibrate_judge()`.
- Bias checks: `check_position_bias()` (A/B order-swap flip rate & consistency) and `check_verbosity_bias()` (Pearson correlation between response length and score).
- Synthetic calibration fixture: [examples/judge_calibration_synthetic.json](examples/judge_calibration_synthetic.json) (`"synthetic": true`, no real human annotators).

### Online-Eval Sampling

[evalgate/sampling.py](evalgate/sampling.py) provides `OnlineSampler` and `SamplingPolicy`:

- Single-pass streaming sampling with priority retention: `error` > `high_latency` > `high_cost` > `random`.
- Seeded RNG reproducibility and stream-order-invariant SHA-256 `deterministic_hash=True` mode.
- Algorithm R reservoir capping (`max_samples`) preserving priority traces ahead of normal random samples.
- `run_online_eval()` runs sampling → trajectory evaluation → optional judge evaluation into an `AgentEvalReport`.

---

## Quickstart

### 1. Offline RAG Demo & Regression Gate (No API Keys Required)

```bash
git clone https://github.com/Muneeb21-hub/evalgate-rag.git
cd evalgate-rag

# Run the synthetic demo dataset and save a demo baseline + HTML/Markdown reports
python -m evalgate run \
  --dataset examples/legal_golden.json \
  --adapter demo \
  --out report.html \
  --md-out report.md \
  --json-out run.json \
  --baseline demo_baseline.json

# Gate a run against the saved baseline (0 = pass, 1 = regression/budget fail, 2 = error)
python -m evalgate gate --report run.json --baseline demo_baseline.json

# Inspect recent SQLite traces
python -m evalgate traces --limit 20
```

### 2. Offline Synthetic Agent-Trace Evaluation & Budget Gate

```bash
# Evaluate synthetic agent traces with budgets and HTML/Markdown reports
python -m evalgate eval-traces \
  --traces examples/agent_traces_synthetic.jsonl \
  --expectations examples/agent_expectations_synthetic.json \
  --json-out agent_run.json \
  --out agent_report.html \
  --md-out agent_report.md \
  --baseline agent_demo_baseline.json \
  --save-baseline \
  --max-p95-latency-ms 1000 \
  --max-total-cost-usd 0.01

# Gate against baseline and budgets
python -m evalgate gate \
  --report agent_run.json \
  --baseline agent_demo_baseline.json \
  --max-p95-latency-ms 1000 \
  --max-total-cost-usd 0.01

# Budget-only gate (no baseline required)
python -m evalgate gate \
  --report agent_run.json \
  --max-p95-latency-ms 1000 \
  --max-total-cost-usd 0.01
```

Optionally install the console script (`pip install -e .`) to invoke `evalgate` directly.

### 3. Running Against AI Lawyers Diary (Real RAG Pipeline)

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
  schemas.py      EvalCase (with optional filters), AdapterResponse, CaseResult, RunReport
  dataset.py      JSON + JSONL golden-dataset loader and validator
  metrics.py      Pure functions: Recall@K, MRR, citation & refusal accuracy, percentiles, cost
  adapters.py     Adapter base + DemoRAGAdapter, HTTPAdapter, AILawyersDiaryAdapter, stubs
  runner.py       Executes cases, extracts [id] & [Court, Citation, Year] citations, scores runs
  trace_model.py  Hierarchical Trace / Span / ToolCall dataclasses + validated JSONL I/O
  trajectory.py   Pure trajectory & tool-call scorers + TrajectoryExpectation / evaluation
  judge.py        Judge ABC, FakeJudge, CallableJudge, Cohen's kappa, position & verbosity bias
  sampling.py     OnlineSampler (priority + reservoir + hash) + AgentEvalReport + run_online_eval
  tracing.py      SQLite TraceStore (v1 traces + v2 agent_traces + ingest_jsonl) + price table
  gate.py         Baseline comparison, agent regression tolerances, absolute cost/latency budgets
  report.py       Self-contained HTML (RAG + agent span timeline) & GitHub-Flavored Markdown reports
  cli.py          CLI: run / eval-traces / gate / traces
examples/
  legal_golden.json                  12 synthetic RAG demo cases (incl. 3 refusal cases)
  legal_golden_real.json             25 sanitised Pakistani case-law benchmark cases (incl. 3 refusal cases)
  agent_traces_synthetic.jsonl       4 synthetic agent traces (labeled synthetic: true)
  agent_expectations_synthetic.json  4 synthetic trajectory expectations
  judge_calibration_synthetic.json   6 synthetic judge calibration items + 2 pairwise cases
baseline.json                        Committed production-pipeline RAG baseline (2026-12-15, n=25)
tests/                               97 unit tests (offline; zero live API calls)
.github/workflows/eval.yml           CI: 97 unit tests + offline RAG & agent demos + budget/regression gates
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

## Regression Gate & Budget Tolerances

Default relative tolerances and optional absolute budgets (configurable via CLI flags or `GateThresholds`):

### Relative Regression Checks

| Check | Tolerance |
|---|---|
| MRR drop | `> 0.02` fails |
| Recall@5 drop | `> 0.02` fails |
| Refusal accuracy drop | any drop fails |
| P95 latency rise | `> 25%` fails (ignored below 50 ms floor) |
| Mean cost rise | `> 25%` fails |
| Tool F1 drop | `> 0.02` fails |
| Sequence match drop | `> 0.02` fails |
| Argument accuracy drop | `> 0.02` fails |
| Task completed drop | `> 0.02` fails |
| Redundant call rate rise | `> 0.05` fails |
| Judge mean score drop | `> 0.02` fails |
| Pass rate drop | optional (`--max-pass-rate-drop`) |

### Absolute Budgets (Optional)

| Flag / Field | Description |
|---|---|
| `--max-p95-latency-ms` / `max_p95_latency_ms` | Maximum allowed P95 latency (ms) |
| `--max-mean-latency-ms` / `max_mean_latency_ms` | Maximum allowed mean latency (ms) |
| `--max-mean-cost-usd` / `max_mean_cost_usd` | Maximum allowed mean cost per query/trace (USD) |
| `--max-total-cost-usd` / `max_total_cost_usd` | Maximum allowed total run cost (USD) |
| `min_judge_kappa` | Minimum required `judge_cohens_kappa` |

---

## Roadmap

- Per-tag metric breakdowns in CLI and HTML/Markdown reports (`exact-citation` vs `doctrinal` vs `refusal`)
- Concurrent / async dataset runner for faster multi-query sweeps
- Token usage passthrough once `HybridSearchResponse` exposes Gemini `usageMetadata`
- OpenTelemetry trace exporter

---

## License

MIT — see [LICENSE](LICENSE). Built by **Muneeb ur Rehman**.
