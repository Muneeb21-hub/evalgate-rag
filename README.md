<div align="center">

# EvalGate (`evalgate-rag`)

**Zero-dependency Python evaluation & observability harness for RAG pipelines and multi-step AI agents.**

[![EvalGate CI](https://github.com/Muneeb21-hub/evalgate-rag/actions/workflows/eval.yml/badge.svg)](https://github.com/Muneeb21-hub/evalgate-rag/actions/workflows/eval.yml)
![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue)
![Dependencies: 0 (stdlib only)](https://img.shields.io/badge/dependencies-0%20(stdlib%20only)-brightgreen)
![Tests: 97 passing](https://img.shields.io/badge/tests-97%20passing-brightgreen)
[![License: MIT](https://img.shields.io/badge/license-MIT-informational)](LICENSE)

[Overview](#overview) ·
[Quickstart](#quickstart) ·
[Benchmarks](#benchmarks) ·
[Python API](#python-api) ·
[CLI Reference](#cli-reference) ·
[Gates & Budgets](#regression-gates--budgets) ·
[Architecture](#architecture) ·
[Testing & CI](#testing--ci)

</div>

---

## Overview

Most LLM evaluation tools pull in heavy SDKs or hide scoring logic behind live API calls. **EvalGate** stays pure Python 3.10+ standard library (`0` runtime dependencies), runs fully offline in CI with deterministic fakes, and still connects directly to production RAG systems when you need real regression numbers.

EvalGate was originally built to evaluate and regression-gate **AI Lawyers Diary's** production legal RAG engine (**Enterprise RAG 2.0**). Version **`0.2.0`** extends the same lightweight core to **agent evaluation and observability** while remaining 100% backward-compatible with v1 RAG workflows and committed baselines.

| Capability | RAG Evaluation (`v1`) | Agent Evaluation & Observability (`v2`) |
|---|---|---|
| **Data model** | `EvalCase` → `AdapterResponse` → `RunReport` | Hierarchical `Trace` → `Span` → `ToolCall` with DAG/cycle validation |
| **Ingestion & storage** | JSON/JSONL golden datasets + flat SQLite `traces` table | Line-numbered streaming JSONL + dual SQLite `agent_traces` table |
| **Metrics & scorers** | Recall@5, MRR, citation accuracy, answer-contains, refusal accuracy, latency P50/P95, cost | Multiset tool P/R/F1, sequence match (`lcs` / `in_order` / `exact`), argument accuracy, success & recovery rates, redundant-call rate, step efficiency, forbidden tools |
| **Qualitative judging** | Substring fragment checks | `Judge` ABC (`FakeJudge`, `CallableJudge`), Cohen's κ, weighted κ (`linear`/`quadratic`), confusion matrix, A/B swap position bias, Pearson verbosity bias |
| **Evaluation mode** | Offline golden suites | Offline suites + priority-retaining `OnlineSampler` (`error` > `high_latency` > `high_cost` > `random`), Algorithm R reservoir capping, SHA-256 hash mode |
| **CI gating** | Relative regression checks vs. baseline | Relative RAG + agent regressions **and** optional absolute cost, latency, and κ budget ceilings |
| **Reporting** | Self-contained HTML (inline CSS) | Self-contained HTML with indented span & tool-call timeline + GitHub-Flavored Markdown |

---

## Quickstart

### Prerequisites & Install

Requires **Python 3.10+**. No third-party packages are needed to run the harness or tests.

```bash
git clone https://github.com/Muneeb21-hub/evalgate-rag.git
cd evalgate-rag

# Optional: install the `evalgate` console script in editable mode
pip install -e .
```

### 1. Offline RAG Demo (`synthetic`, No API Keys)

Runs the deterministic `DemoRAGAdapter` over the 12 **synthetic** sample cases ([examples/legal_golden.json](examples/legal_golden.json)) and writes HTML, Markdown, and JSON artifacts:

```bash
python -m evalgate run \
  --dataset examples/legal_golden.json \
  --adapter demo \
  --out report.html \
  --md-out report.md \
  --json-out run.json \
  --baseline demo_baseline.json

# Gate a run against the saved baseline (0 = pass, 1 = regression/budget breach, 2 = error)
python -m evalgate gate --report run.json --baseline demo_baseline.json

# Inspect recent SQLite traces
python -m evalgate traces --limit 20
```

### 2. Offline Agent-Trace Evaluation & Budget Gate (`synthetic`, No API Keys)

Evaluates the 4 **synthetic** traces ([examples/agent_traces_synthetic.jsonl](examples/agent_traces_synthetic.jsonl)) against paired **synthetic** expectations ([examples/agent_expectations_synthetic.json](examples/agent_expectations_synthetic.json)) with explicit latency and cost ceilings:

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

# Gate against baseline AND absolute budgets
python -m evalgate gate \
  --report agent_run.json \
  --baseline agent_demo_baseline.json \
  --max-p95-latency-ms 1000 \
  --max-total-cost-usd 0.01

# Budget-only gate (no baseline file required)
python -m evalgate gate \
  --report agent_run.json \
  --max-p95-latency-ms 1000 \
  --max-total-cost-usd 0.01
```

### 3. Production RAG Pipeline (`ai-lawyers-diary`)

Copy `.env.example` and configure **either** the deployed Firebase Callable endpoint **or** your local `ai_lawyers_diary` checkout path (never commit `.env`):

```bash
cp .env.example .env
```

**Option A — Local Node Bridge (`executeHybridSearch`):**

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

## Benchmarks

### Production Pipeline (`production-pipeline`)

Executed on **2026-12-15** against **AI Lawyers Diary Enterprise RAG 2.0** (`executeHybridSearch`, L2 Redis cache bypassed) using the sanitised 25-query Golden Benchmark ([examples/legal_golden_real.json](examples/legal_golden_real.json)). Full run artifact committed in [baseline.json](baseline.json).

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

<details>
<summary><strong>AI Lawyers Diary Adapter Details (Enterprise RAG 2.0)</strong></summary>

`AILawyersDiaryAdapter` ([evalgate/adapters.py](evalgate/adapters.py)) connects to AI Lawyers Diary with zero production code changes:

- **Corpus & Indexing:** Contextual hybrid retrieval over **10,243 Pakistani court judgments** (**159,834 vectors**) using `gemini-embedding-2` (768-dim dense) + deterministic FNV-1a legal sparse vectors in Pinecone Serverless (`dotproduct`), fused via RRF with Firestore BM25.
- **Reranking & Citator Filtering:** Cross-encoder reranking over top-20 RRF candidates via `bge-reranker-v2-m3` (deduplicated to top 5 judgments) with overruled-precedent exclusion (`status != "overruled"`).
- **Evidence Gate & Refusal Mapping:** Enforces the `0.28` rerank score threshold (`evaluateLocalEvidence`). When `fallback: true` or the local refusal phrase is returned, `refused=True` and `retrieved_sources=[]`.
- **Cache Bypass:** Local Node bridge injects a `caseContext` nonce by default to bypass L2 Redis response caching and measure true retrieval + generation latency.
- **Token & Cost Accounting:** Because `HybridSearchResponse` logs Gemini `usageMetadata` server-side only, `AILawyersDiaryAdapter` faithfully records **latency only** (`input_tokens=0`, `output_tokens=0`, `cost_usd=$0.000000`).

</details>

### Offline Synthetic Demos (`synthetic`)

> The tables below use **synthetic demo fixtures only** (not real production traffic, users, or legal authority). They exist to verify EvalGate deterministically in CI with zero secrets.

**RAG Demo (`examples/legal_golden.json`, `synthetic`, `n=12`)**

| Metric | Value |
|---|---|
| **Pass rate** | 100.0% (12/12) |
| **Recall@5 / MRR** | 1.000 / 1.000 |
| **Citation / Refusal accuracy** | 1.000 / 1.000 |
| **Latency P50 / P95** | 0.1 ms / 0.1 ms |
| **Mean cost / query** | $0.000000 |

**Agent-Trace Demo (`examples/agent_traces_synthetic.jsonl`, `synthetic`, `n=4`)**

| Metric | Value | Notes |
|---|---|---|
| **Pass rate** | **75.0%** (3/4) | `syn-trace-001`, `syn-trace-002`, `syn-trace-004` pass; `syn-trace-003` fails (`status="error"`) |
| **Task completed** | **75.0%** | Fraction of traces with `status == "ok"` |
| **Tool precision / recall** | **0.875 / 1.000** | `syn-trace-002` retries `lookup_statute` once (`[1.0, 0.5, 1.0, 1.0]`) |
| **Tool recovery rate** | **0.750** | `syn-trace-002` recovers after timeout; `syn-trace-003` does not |
| **Redundant call rate** | **0.000** | Retrying a failed call is not counted as redundant |
| **Latency P50 / P95** | **210.0 ms / 780.0 ms** | Sorted synthetic latencies: `[95.0, 210.0, 420.0, 780.0]` ms |
| **Total cost** | **$0.000800** | Recorded synthetic span costs (`$0.0005 + $0.0002 + $0.0 + $0.0001`) |

---

## Python API

### Score Agent Traces & Tool Calls

```python
from evalgate import (
    evaluate_traces,
    load_traces_jsonl,
    load_trajectory_expectations,
)

traces = load_traces_jsonl("examples/agent_traces_synthetic.jsonl")
expectations = load_trajectory_expectations("examples/agent_expectations_synthetic.json")
aggregate, scores = evaluate_traces(traces, expectations)

print(aggregate["pass_rate"], aggregate["tool_precision"], aggregate["tool_recovery_rate"])
# 0.75 0.875 0.75
```

### Calibrate a Judge & Run Bias Checks (Offline with `FakeJudge`)

No live HTTP/API judge client is bundled — implement `Judge` or wrap a Python function with `CallableJudge`, and validate it offline with Cohen's κ and bias checks before trusting its scores:

```python
from evalgate import (
    FakeJudge,
    calibrate_judge,
    check_position_bias,
    check_verbosity_bias,
    load_judge_calibration_set,
)

rubric, items, human_labels, pairs = load_judge_calibration_set(
    "examples/judge_calibration_synthetic.json"
)
judge = FakeJudge(
    label_map={hl.item_id: hl.label for hl in human_labels},
    scorer=lambda item, r: "pass" if "Grounded" in item.response else "fail",
)

cal = calibrate_judge(judge, items, human_labels, rubric, min_kappa=0.6)
pos = check_position_bias(judge, pairs, rubric, max_flip_rate=0.1)
verb = check_verbosity_bias(items, cal.verdicts, max_abs_correlation=0.5)

print(cal.cohens_kappa, cal.kappa_band, pos.flip_rate, round(verb.length_score_correlation, 3))
```

### Online-Eval Sampling, Budget Gates & Reports

```python
from evalgate import (
    GateThresholds,
    SamplingPolicy,
    check_budgets,
    load_traces_jsonl,
    render_agent_html,
    render_markdown,
    run_online_eval,
)

traces = load_traces_jsonl("examples/agent_traces_synthetic.jsonl")
policy = SamplingPolicy(
    sample_rate=0.25,
    max_samples=50,
    always_sample_errors=True,
    high_latency_ms=500.0,
    deterministic_hash=True,
)
report = run_online_eval(traces, policy=policy, dataset_name="agent-synthetic-demo")
verdict = check_budgets(
    report,
    GateThresholds(max_p95_latency_ms=1000.0, max_total_cost_usd=0.01),
)

html = render_agent_html(report, verdict, traces=traces)
markdown = render_markdown(report, verdict)
```

### Adding a Custom RAG Adapter

```python
from evalgate.adapters import Adapter
from evalgate.schemas import AdapterResponse

class MyRAGAdapter(Adapter):
    name = "my-rag"
    model = "your-model-name"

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

## CLI Reference

| Command | Purpose | Key Flags |
|---|---|---|
| `evalgate run` | Run a golden RAG dataset through an adapter | `--dataset`, `--adapter`, `--endpoint`, `--out`, `--md-out`, `--json-out`, `--baseline`, `--save-baseline`, `--trace-db`, `--no-trace` |
| `evalgate eval-traces` | Sample & score agent traces from JSONL | `--traces`, `--expectations`, `--sample-rate`, `--max-samples`, `--high-latency-ms`, `--high-cost-usd`, `--seed`, `--deterministic-hash`, `--out`, `--md-out`, `--json-out`, `--baseline`, `--save-baseline`, budget flags |
| `evalgate gate` | Gate a RAG or agent JSON report against a baseline and/or budgets | `--report`, `--baseline` *(optional)*, `--max-mrr-drop`, `--max-recall-drop`, `--max-tool-f1-drop`, `--max-task-completed-drop`, `--max-pass-rate-drop`, `--max-p95-latency-ms`, `--max-mean-latency-ms`, `--max-mean-cost-usd`, `--max-total-cost-usd` |
| `evalgate traces` | Inspect recent flat SQLite RAG traces | `--limit`, `--trace-db` |

**CI Exit Codes:** `0` = passed · `1` = regression or budget breach · `2` = invalid input, missing file, or schema error.

---

## Regression Gates & Budgets

### Relative Regression Tolerances (`compare_reports`)

| Metric | Default Tolerance | Scope |
|---|---|---|
| `mrr` drop | `> 0.02` fails | RAG |
| `recall_at_5` drop | `> 0.02` fails | RAG |
| `refusal_accuracy` drop | any drop fails (`> 0.0`) | RAG |
| `latency_p95_ms` rise | `> 25%` fails (ignored below `50 ms` floor) | RAG & Agent |
| `mean_cost_usd` rise | `> 25%` fails | RAG & Agent |
| `tool_f1` drop | `> 0.02` fails | Agent |
| `sequence_match` drop | `> 0.02` fails | Agent |
| `argument_accuracy` drop | `> 0.02` fails | Agent |
| `task_completed` drop | `> 0.02` fails | Agent |
| `redundant_call_rate` rise | `> 0.05` fails | Agent |
| `judge_mean_score` drop | `> 0.02` fails | Agent |
| `pass_rate` drop | optional (`--max-pass-rate-drop`) | RAG & Agent |

### Absolute Budget Ceilings (`check_budgets`)

Combine with relative gates to prevent slow metric creep across releases, or run standalone without a baseline file:

| Field / CLI Flag | Description |
|---|---|
| `max_p95_latency_ms` / `--max-p95-latency-ms` | Hard ceiling on P95 latency (ms) |
| `max_mean_latency_ms` / `--max-mean-latency-ms` | Hard ceiling on mean latency (ms) |
| `max_mean_cost_usd` / `--max-mean-cost-usd` | Hard ceiling on mean cost per query/trace (USD) |
| `max_total_cost_usd` / `--max-total-cost-usd` | Hard ceiling on total run cost (USD) |
| `min_judge_kappa` *(Python API)* | Minimum required `judge_cohens_kappa` |

---

## Architecture

```text
Golden RAG Dataset (.json/.jsonl) ──► dataset.py ──► runner.py ──► RunReport ──┐
                                                                               ├──► gate.py ──► report.py
Agent Traces (.jsonl) ──► trace_model.py ──► sampling.py ──► trajectory.py ────┤    (relative   (HTML &
                                │                └────────► judge.py ──────────┘    + budgets)  Markdown)
                                ▼
                           tracing.py (SQLite: `traces` + `agent_traces`)
```

```text
evalgate/
  schemas.py      EvalCase, AdapterResponse, CaseResult, RunReport
  dataset.py      JSON/JSONL golden-dataset loader and validator
  metrics.py      Recall@K, MRR, citation & refusal accuracy, percentiles, cost
  adapters.py     Adapter base, DemoRAGAdapter, HTTPAdapter, AILawyersDiaryAdapter, stubs
  runner.py       Dataset execution, citation extraction ([id] & [Court, Citation, Year])
  trace_model.py  Trace / Span / ToolCall dataclasses, DAG checks, streaming JSONL I/O
  trajectory.py   Deterministic tool-call & trajectory scorers + expectation loader
  judge.py        Judge ABC, FakeJudge, CallableJudge, Cohen's κ, position & verbosity bias
  sampling.py     OnlineSampler (priority + reservoir + SHA-256 hash) & AgentEvalReport
  tracing.py      SQLite TraceStore (`traces` + `agent_traces` + ingest_jsonl) & price table
  gate.py         Relative regression comparison & absolute cost/latency/κ budget checks
  report.py       Self-contained HTML (incl. span timeline) & GitHub-Flavored Markdown reports
  cli.py          CLI: run / eval-traces / gate / traces
examples/
  legal_golden.json                  12 synthetic RAG demo cases (incl. 3 refusal cases)
  legal_golden_real.json             25 sanitised Pakistani case-law benchmark cases
  agent_traces_synthetic.jsonl       4 synthetic agent traces (labeled synthetic: true)
  agent_expectations_synthetic.json  4 synthetic trajectory expectations
  judge_calibration_synthetic.json   6 synthetic judge calibration items + 2 pairwise cases
baseline.json                        Committed production-pipeline RAG baseline (2026-12-15, n=25)
tests/                               97 offline unit tests (stdlib unittest)
.github/workflows/eval.yml           CI: 97 tests + offline RAG & agent demos + budget gates
```

---

## Testing & CI

EvalGate uses Python's standard-library **`unittest`** (no `pytest` required):

```bash
python -m unittest discover -s tests -v
```

| Test Module | Tests | Coverage |
|---|---|---|
| `test_metrics.py`, `test_dataset.py`, `test_gate.py`, `test_runner.py`, `test_ai_lawyers_diary_adapter.py` | 48 | v1 RAG metrics, loader, relative gate, runner, mocked ALD adapter |
| `test_trace_model.py` | 16 | `ToolCall`/`Span`/`Trace` validation, cycles/orphans, wall-clock latency, JSONL I/O, SQLite `agent_traces` |
| `test_trajectory.py` | 10 | Hand-computed multiset P/R/F1, LCS/in-order/exact, argument matching, recovery, redundancy, efficiency |
| `test_judge.py` | 9 | Hand-computed Cohen's κ & weighted κ, confusion matrices, position & verbosity bias, `FakeJudge`/`CallableJudge` |
| `test_sampling_and_budgets.py` | 8 | Priority triggers, reservoir capping, seed/hash determinism, budgets, agent regressions, CLI exit codes |
| `test_report.py` | 6 | RAG & agent HTML/Markdown rendering, budget-only tables, XSS & pipe escaping, CLI `--out`/`--md-out` |
| **Total** | **97** | **100% offline · 0 secrets · 0 live API calls** |

Every push and pull request runs [.github/workflows/eval.yml](.github/workflows/eval.yml) on Python `3.12`: executes all 97 unit tests, runs both offline synthetic demos (RAG and agent-trace), enforces regression and budget gates, and uploads `report.html`, `run.json`, `agent_run.json`, `agent_report.html`, and `agent_report.md` as workflow artifacts.

---

## Roadmap

- Per-tag metric breakdowns in CLI and HTML/Markdown reports (`exact-citation` vs. `doctrinal` vs. `refusal`)
- Concurrent / async dataset runner for faster multi-query sweeps
- Token usage passthrough once `HybridSearchResponse` exposes Gemini `usageMetadata`
- OpenTelemetry trace exporter

---

## License

MIT — see [LICENSE](LICENSE). Built by **Muneeb ur Rehman**.
