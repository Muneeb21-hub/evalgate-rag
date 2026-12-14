"""Adapters: the interface between EvalGate and the system under test.

An adapter answers one question and reports which sources it retrieved,
whether it refused, and its token usage. Implement ``answer()`` to plug
in your own RAG pipeline, agent, or hosted endpoint.
"""

from __future__ import annotations

import atexit
import json
import os
import queue
import re
import subprocess
import threading
import urllib.error
import urllib.request
import uuid
from abc import ABC, abstractmethod
from collections import Counter, deque
from pathlib import Path
from typing import Any

from .schemas import AdapterResponse, EvalCase


class Adapter(ABC):
    """Base class for systems under test."""

    name: str = "adapter"
    model: str = "unknown"

    @abstractmethod
    def answer(self, question: str) -> AdapterResponse:
        """Answer one question, reporting retrieved sources and refusal."""
        raise NotImplementedError

    def answer_case(self, case: EvalCase) -> AdapterResponse:
        """Answer an EvalCase; subclasses may use case metadata such as filters."""
        return self.answer(case.question)

    def close(self) -> None:
        """Release any resources held by the adapter."""
        return None


# --------------------------------------------------------------------------
# Demo adapter: in-memory keyword retrieval over a small synthetic corpus.
# The corpus is illustrative sample content, NOT real legal authority.
# It exists so the demo dataset produces meaningful metrics offline.
# --------------------------------------------------------------------------

DEMO_CORPUS: list[dict[str, str]] = [
    {
        "id": "crpc-497-bail",
        "title": "Bail in non-bailable offences (CrPC section 497, summary)",
        "text": (
            "Under section 497 of the Code of Criminal Procedure, bail in a "
            "non-bailable offence may be granted where the case requires "
            "further inquiry, and is generally refused where reasonable "
            "grounds exist to believe the accused committed an offence "
            "punishable with death or life imprisonment. Women, minors, and "
            "sick or infirm accused may be released on bail as an exception. "
            "Statutory delay in trial can also ground a bail application."
        ),
    },
    {
        "id": "crpc-fir-154",
        "title": "Recording an FIR (CrPC section 154, summary)",
        "text": (
            "Section 154 of the Code of Criminal Procedure requires the "
            "officer in charge of a police station to record information "
            "about a cognizable offence in writing, read it back to the "
            "informant, obtain their signature, and provide a free copy of "
            "the first information report (FIR)."
        ),
    },
    {
        "id": "habeas-corpus",
        "title": "Habeas corpus petitions (summary)",
        "text": (
            "A habeas corpus petition asks the High Court to direct that a "
            "detained person be produced before the court so the legality of "
            "the detention can be examined. If the detention is found "
            "unlawful, the court orders the person's release."
        ),
    },
    {
        "id": "contract-offer-acceptance",
        "title": "Offer and acceptance in contract formation (summary)",
        "text": (
            "A contract is formed when an offer is accepted unconditionally "
            "and the acceptance is communicated to the offeror. A counter "
            "offer rejects the original offer. Consideration and lawful "
            "object are also required for a valid agreement."
        ),
    },
    {
        "id": "family-maintenance",
        "title": "Maintenance for wife and children (summary)",
        "text": (
            "A husband is liable to maintain his wife during the subsistence "
            "of marriage, and a father is liable to maintain his minor "
            "children. Family courts may fix monthly maintenance keeping in "
            "view the parties' means, and interim maintenance can be ordered "
            "while the suit is pending."
        ),
    },
    {
        "id": "rent-eviction",
        "title": "Eviction of tenants and rent default (summary)",
        "text": (
            "A landlord may seek eviction of a tenant on grounds including "
            "wilful default in payment of rent, subletting without consent, "
            "or personal bona fide need of the premises, subject to the "
            "applicable rent restriction law and notice requirements."
        ),
    },
    {
        "id": "cheque-dishonour-489f",
        "title": "Dishonour of cheque (PPC section 489-F, summary)",
        "text": (
            "Section 489-F of the Pakistan Penal Code penalises dishonestly "
            "issuing a cheque that is dishonoured on presentation, where the "
            "cheque was issued towards repayment of a loan or fulfilment of "
            "an obligation. Dishonest intent is an essential ingredient."
        ),
    },
    {
        "id": "child-custody",
        "title": "Custody of minors (summary)",
        "text": (
            "In custody disputes the welfare of the minor is the paramount "
            "consideration. Courts consider the child's age, health, "
            "education, and emotional attachment, and may grant visitation "
            "rights to the non-custodial parent."
        ),
    },
    {
        "id": "limitation-period",
        "title": "Limitation periods for suits (summary)",
        "text": (
            "The Limitation Act prescribes the period within which suits, "
            "appeals, and applications must be filed. Time generally runs "
            "from when the cause of action accrues, and courts may condone "
            "delay where sufficient cause is shown for appeals."
        ),
    },
    {
        "id": "inheritance-shares",
        "title": "Inheritance shares of legal heirs (summary)",
        "text": (
            "On the death of a Muslim, the estate devolves on the legal "
            "heirs in fixed shares after payment of funeral expenses and "
            "debts and execution of a valid will up to one third of the "
            "estate. A widow's share depends on whether children survive."
        ),
    },
    {
        "id": "consumer-complaint",
        "title": "Consumer complaints for defective goods (summary)",
        "text": (
            "A consumer may file a complaint before the consumer court for "
            "defective goods or faulty services, ordinarily within thirty "
            "days of the cause of action, after serving a legal notice on "
            "the manufacturer or service provider."
        ),
    },
    {
        "id": "labour-wages",
        "title": "Payment of wages to workers (summary)",
        "text": (
            "Employers must pay wages to workers within the prescribed wage "
            "period without unauthorised deductions. Delayed or withheld "
            "wages can be claimed before the labour court or the authority "
            "under the payment of wages law."
        ),
    },
]

_STOPWORDS = {
    "a", "an", "the", "is", "are", "was", "were", "be", "been", "what",
    "when", "where", "which", "who", "whom", "how", "can", "could", "may",
    "might", "do", "does", "did", "in", "on", "of", "for", "to", "and",
    "or", "if", "under", "about", "me", "my", "i", "it", "this", "that",
    "with", "without", "within", "from", "by", "at", "as", "an",
    "should", "will", "would", "shall", "must", "there", "their", "they",
}


def _tokens(text: str) -> list[str]:
    return [t for t in re.findall(r"[a-z0-9]+", text.lower()) if t not in _STOPWORDS]


class DemoRAGAdapter(Adapter):
    """Keyword-retrieval demo over DEMO_CORPUS.

    Mirrors a grounded RAG system with a refusal feature: when no chunk
    passes the evidence threshold, it refuses instead of guessing.
    """

    name = "demo"
    model = "demo-keyword-rag"

    def __init__(self, top_k: int = 3, min_score: int = 2) -> None:
        self.top_k = top_k
        self.min_score = min_score
        self._index = {
            doc["id"]: Counter(_tokens(doc["title"] + " " + doc["text"]))
            for doc in DEMO_CORPUS
        }
        self._docs = {doc["id"]: doc for doc in DEMO_CORPUS}

    def _retrieve(self, question: str) -> list[tuple[str, int]]:
        query_terms = set(_tokens(question))
        scored = []
        for doc_id, counts in self._index.items():
            score = sum(1 for term in query_terms if counts.get(term))
            if score:
                scored.append((doc_id, score))
        scored.sort(key=lambda item: (-item[1], item[0]))
        return scored[: self.top_k]

    def answer(self, question: str) -> AdapterResponse:
        hits = self._retrieve(question)
        input_tokens = len(question.split())
        if not hits or hits[0][1] < self.min_score:
            answer = (
                "I don't have enough reliable evidence in my sources to "
                "answer that, so I won't guess."
            )
            return AdapterResponse(
                answer=answer,
                retrieved_sources=[],
                refused=True,
                input_tokens=input_tokens,
                output_tokens=len(answer.split()),
            )
        retrieved = [doc_id for doc_id, _ in hits]
        top = self._docs[retrieved[0]]
        answer = (
            f"According to [{top['id']}] ({top['title']}): {top['text']} "
            "This is general information, not legal advice."
        )
        return AdapterResponse(
            answer=answer,
            retrieved_sources=retrieved,
            refused=False,
            input_tokens=input_tokens,
            output_tokens=len(answer.split()),
        )


class HTTPAdapter(Adapter):
    """POSTs {"question": ...} to an endpoint and parses the JSON reply.

    Expected response JSON:
        {"answer": str, "retrieved_sources": [str], "refused": bool,
         "input_tokens": int, "output_tokens": int}
    Only ``answer`` is required; the rest default sensibly.
    """

    name = "http"

    def __init__(self, endpoint: str, timeout: float = 30.0) -> None:
        if not endpoint.startswith(("http://", "https://")):
            raise ValueError(f"Endpoint must be an http(s) URL, got {endpoint!r}")
        self.endpoint = endpoint
        self.timeout = timeout
        self.model = endpoint

    def answer(self, question: str) -> AdapterResponse:
        payload = json.dumps({"question": question}).encode("utf-8")
        request = urllib.request.Request(
            self.endpoint,
            data=payload,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            with urllib.request.urlopen(request, timeout=self.timeout) as response:
                body = response.read().decode("utf-8")
        except urllib.error.URLError as exc:
            raise RuntimeError(
                f"HTTP adapter could not reach {self.endpoint}: {exc}"
            ) from exc
        try:
            data = json.loads(body)
        except json.JSONDecodeError as exc:
            raise RuntimeError(
                f"HTTP adapter got non-JSON response from {self.endpoint}: "
                f"{body[:200]!r}"
            ) from exc
        if "answer" not in data:
            raise RuntimeError(
                f"HTTP adapter response missing 'answer' field: {data!r}"
            )
        return AdapterResponse(
            answer=str(data["answer"]),
            retrieved_sources=[str(s) for s in data.get("retrieved_sources", [])],
            refused=bool(data.get("refused", False)),
            input_tokens=int(data.get("input_tokens", 0)),
            output_tokens=int(data.get("output_tokens", 0)),
        )


class GeminiAdapter(Adapter):
    """Stub — wire up your Gemini pipeline here.

    To implement: call the Gemini API with your retrieval context, return
    the answer plus the source ids you grounded on, set ``refused=True``
    when your evidence threshold is not met, and report token usage from
    the API response. Requires your own API key; EvalGate ships no keys
    and makes no network calls on your behalf.
    """

    name = "gemini"

    def answer(self, question: str) -> AdapterResponse:
        raise NotImplementedError(
            "GeminiAdapter is a stub. Implement answer() using your Gemini "
            "pipeline and API key — see the class docstring in adapters.py."
        )


class GroqAdapter(Adapter):
    """Stub — wire up your Groq pipeline here. See GeminiAdapter."""

    name = "groq"

    def answer(self, question: str) -> AdapterResponse:
        raise NotImplementedError(
            "GroqAdapter is a stub. Implement answer() using your Groq "
            "pipeline and API key — see the class docstring in adapters.py."
        )


_ALD_LOCAL_REFUSAL_PHRASE = (
    "I could not find relevant Pakistani case law on this specific point"
)

_NODE_BRIDGE_SCRIPT = r"""
'use strict';
const fs = require('fs');
const path = require('path');
const readline = require('readline');

const writeStdout = process.stdout.write.bind(process.stdout);
const logErr = (...args) => {
  process.stderr.write(args.map((a) => (typeof a === 'string' ? a : JSON.stringify(a))).join(' ') + '\n');
};
console.log = logErr;
console.info = logErr;
console.warn = logErr;
console.debug = logErr;

const projectDir = path.resolve(process.argv[1]);

function loadModule(name) {
  const candidates = [
    path.join(projectDir, 'functions', 'node_modules', name),
    path.join(projectDir, 'node_modules', name),
    name,
  ];
  for (const p of candidates) {
    try {
      return require(p);
    } catch (_) {}
  }
  throw new Error(`Unable to resolve Node module '${name}' inside ${projectDir}`);
}

const dotenv = loadModule('dotenv');
for (const rel of ['functions/.env', 'functions/.secret.local', '.env']) {
  const envPath = path.join(projectDir, rel);
  if (fs.existsSync(envPath)) {
    dotenv.config({ path: envPath });
  }
}

process.env.REDIS_TIMEOUT_MS = process.env.REDIS_TIMEOUT_MS || '2000';
process.env.RERANK_TIMEOUT_MS = process.env.RERANK_TIMEOUT_MS || '18000';

const admin = loadModule('firebase-admin');
if (!admin.apps.length) {
  const gac = process.env.GOOGLE_APPLICATION_CREDENTIALS;
  const fallbackSa = path.join(projectDir, 'functions', 'service-account.json');
  const saPath = gac && fs.existsSync(gac) ? gac : (fs.existsSync(fallbackSa) ? fallbackSa : null);
  if (saPath) {
    admin.initializeApp({
      credential: admin.credential.cert(JSON.parse(fs.readFileSync(saPath, 'utf8'))),
    });
  } else {
    admin.initializeApp();
  }
}

const hybridSearchPath = path.join(projectDir, 'functions', 'lib', 'caseLaw', 'hybridSearch.js');
if (!fs.existsSync(hybridSearchPath)) {
  throw new Error(`Compiled pipeline not found at ${hybridSearchPath}`);
}
const { executeHybridSearch } = require(hybridSearchPath);

const rl = readline.createInterface({ input: process.stdin, crlfDelay: Infinity });
rl.on('line', async (line) => {
  if (!line.trim()) return;
  let req;
  try {
    req = JSON.parse(line);
  } catch (err) {
    writeStdout(JSON.stringify({ id: null, ok: false, error: `Invalid bridge JSON: ${err.message}` }) + '\n');
    return;
  }
  try {
    const result = await executeHybridSearch({
      data: req.payload || {},
      auth: { uid: 'evalgate_runner' },
    });
    writeStdout(JSON.stringify({ id: req.id, ok: true, result }) + '\n');
  } catch (err) {
    writeStdout(
      JSON.stringify({
        id: req.id,
        ok: false,
        error: err && err.message ? err.message : String(err),
      }) + '\n'
    );
  }
});

rl.on('close', () => {
  process.exit(0);
});
"""


def _env_flag(name: str, default: bool) -> bool:
    raw = os.environ.get(name)
    if raw is None:
        return default
    return raw.strip().lower() not in {"0", "false", "no", "off"}


def _extract_canonical_source_id(source: dict[str, Any]) -> str | None:
    citation = str(source.get("citation") or "").strip()
    if citation and citation.lower() != "unreported decision":
        return citation
    case_no = str(source.get("case_no") or "").strip()
    if case_no:
        return case_no
    return None


def _extract_token_usage(data: dict[str, Any]) -> tuple[int, int]:
    usage = data.get("usage") if isinstance(data.get("usage"), dict) else {}
    input_tokens = int(
        data.get("input_tokens")
        or usage.get("input_tokens")
        or usage.get("promptTokenCount")
        or 0
    )
    output_tokens = int(
        data.get("output_tokens")
        or usage.get("output_tokens")
        or usage.get("candidatesTokenCount")
        or 0
    )
    return input_tokens, output_tokens


class AILawyersDiaryAdapter(Adapter):
    """Adapter for the AI Lawyers Diary production RAG pipeline (Enterprise RAG 2.0).

    Connects either to the deployed Firebase Callable endpoint
    (``hybridCaseLawSearch`` via ``EVALGATE_ALD_ENDPOINT``) or directly to the
    compiled in-process TypeScript engine (``executeHybridSearch`` via a Node
    worker when ``EVALGATE_ALD_PROJECT_DIR`` is configured).
    """

    name = "ai-lawyers-diary"

    def __init__(
        self,
        *,
        endpoint: str | None = None,
        auth_token: str | None = None,
        project_dir: str | None = None,
        timeout: float | None = None,
        bypass_cache: bool | None = None,
        model: str | None = None,
    ) -> None:
        self.endpoint = (
            endpoint
            if endpoint is not None
            else os.environ.get("EVALGATE_ALD_ENDPOINT", "")
        ).strip()
        self.auth_token = (
            auth_token
            if auth_token is not None
            else os.environ.get("EVALGATE_ALD_AUTH_TOKEN", "")
        ).strip()
        self.project_dir = (
            project_dir
            if project_dir is not None
            else os.environ.get("EVALGATE_ALD_PROJECT_DIR", "")
        ).strip()
        if timeout is not None:
            self.timeout = float(timeout)
        else:
            self.timeout = float(os.environ.get("EVALGATE_ALD_TIMEOUT_SECONDS", "120"))
        self.bypass_cache = (
            bypass_cache
            if bypass_cache is not None
            else _env_flag("EVALGATE_ALD_BYPASS_CACHE", True)
        )
        self.model = (
            model
            or os.environ.get("EVALGATE_ALD_MODEL")
            or os.environ.get("GEMINI_PRIMARY_MODEL")
            or "ai-lawyers-diary-rag-v2"
        )

        if self.endpoint and not self.endpoint.startswith(("http://", "https://")):
            raise ValueError(
                f"EVALGATE_ALD_ENDPOINT must be an http(s) URL, got {self.endpoint!r}"
            )
        if not self.endpoint and not self.project_dir:
            raise ValueError(
                "AILawyersDiaryAdapter requires either EVALGATE_ALD_ENDPOINT "
                "(Firebase Callable URL) or EVALGATE_ALD_PROJECT_DIR "
                "(local path to the ai_lawyers_diary repo)."
            )

        self._proc: subprocess.Popen[str] | None = None
        self._stdout_queue: queue.Queue[str | None] | None = None
        self._stderr_tail: deque[str] = deque(maxlen=40)
        self._req_counter = 0
        self._atexit_registered = False

    def _build_payload(
        self, question: str, filters: dict[str, Any] | None = None
    ) -> dict[str, Any]:
        payload: dict[str, Any] = {"query": question}
        if filters:
            payload["filters"] = dict(filters)
        if self.bypass_cache:
            payload["caseContext"] = f"evalgate_{uuid.uuid4().hex[:12]}"
        return payload

    def _call_http(self, payload: dict[str, Any]) -> dict[str, Any]:
        body = json.dumps({"data": payload}).encode("utf-8")
        headers = {"Content-Type": "application/json"}
        if self.auth_token:
            headers["Authorization"] = f"Bearer {self.auth_token}"
        request = urllib.request.Request(
            self.endpoint, data=body, headers=headers, method="POST"
        )
        try:
            with urllib.request.urlopen(request, timeout=self.timeout) as response:
                raw = response.read().decode("utf-8")
        except urllib.error.URLError as exc:
            raise RuntimeError(
                f"AILawyersDiaryAdapter HTTP request to {self.endpoint} failed: {exc}"
            ) from exc

        try:
            parsed = json.loads(raw)
        except json.JSONDecodeError as exc:
            raise RuntimeError(
                f"AILawyersDiaryAdapter got non-JSON response: {raw[:200]!r}"
            ) from exc

        if not isinstance(parsed, dict):
            raise RuntimeError(
                f"AILawyersDiaryAdapter expected JSON object, got {type(parsed).__name__}"
            )
        if parsed.get("error"):
            raise RuntimeError(
                f"AILawyersDiaryAdapter endpoint error: {parsed['error']!r}"
            )
        result = parsed.get("result", parsed)
        if not isinstance(result, dict):
            raise RuntimeError(
                f"AILawyersDiaryAdapter unexpected result shape: {result!r}"
            )
        return result

    def _start_node_bridge(self) -> None:
        if self._proc is not None and self._proc.poll() is None:
            return
        project_path = Path(self.project_dir)
        if not project_path.exists():
            raise RuntimeError(
                f"EVALGATE_ALD_PROJECT_DIR does not exist: {self.project_dir!r}"
            )

        self._stderr_tail.clear()
        self._stdout_queue = queue.Queue()
        self._proc = subprocess.Popen(
            ["node", "-e", _NODE_BRIDGE_SCRIPT, str(project_path)],
            cwd=str(project_path),
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            encoding="utf-8",
            bufsize=1,
        )

        def _read_stdout(stream: Any, q: queue.Queue[str | None]) -> None:
            try:
                for line in stream:
                    q.put(line)
            finally:
                q.put(None)

        def _read_stderr(stream: Any, tail: deque[str]) -> None:
            for line in stream:
                tail.append(line.rstrip("\r\n"))

        threading.Thread(
            target=_read_stdout, args=(self._proc.stdout, self._stdout_queue), daemon=True
        ).start()
        threading.Thread(
            target=_read_stderr, args=(self._proc.stderr, self._stderr_tail), daemon=True
        ).start()

        if not self._atexit_registered:
            atexit.register(self.close)
            self._atexit_registered = True

    def _call_node_bridge(self, payload: dict[str, Any]) -> dict[str, Any]:
        self._start_node_bridge()
        assert self._proc is not None and self._proc.stdin is not None
        assert self._stdout_queue is not None

        self._req_counter += 1
        req_id = self._req_counter
        request_line = json.dumps({"id": req_id, "payload": payload}) + "\n"
        try:
            self._proc.stdin.write(request_line)
            self._proc.stdin.flush()
        except OSError as exc:
            stderr_context = "\n".join(self._stderr_tail)
            self.close()
            raise RuntimeError(
                f"Failed writing to Node bridge: {exc}\n{stderr_context}"
            ) from exc

        try:
            line = self._stdout_queue.get(timeout=self.timeout)
        except queue.Empty as exc:
            self.close()
            raise RuntimeError(
                f"AILawyersDiaryAdapter Node bridge timed out after {self.timeout}s"
            ) from exc

        if line is None:
            stderr_context = "\n".join(self._stderr_tail)
            self.close()
            raise RuntimeError(
                "AILawyersDiaryAdapter Node bridge exited unexpectedly.\n"
                + stderr_context
            )

        try:
            reply = json.loads(line)
        except json.JSONDecodeError as exc:
            raise RuntimeError(
                f"AILawyersDiaryAdapter Node bridge emitted invalid JSON: {line[:200]!r}"
            ) from exc

        if not reply.get("ok"):
            raise RuntimeError(
                f"AILawyersDiaryAdapter pipeline error: {reply.get('error', 'unknown error')}"
            )
        result = reply.get("result")
        if not isinstance(result, dict):
            raise RuntimeError(
                f"AILawyersDiaryAdapter unexpected Node result: {result!r}"
            )
        return result

    def _parse_response(self, data: dict[str, Any]) -> AdapterResponse:
        answer = str(data.get("answer") or "")
        refused = bool(data.get("fallback", False)) or (
            _ALD_LOCAL_REFUSAL_PHRASE.lower() in answer.lower()
        )

        retrieved_sources: list[str] = []
        if not refused:
            seen: set[str] = set()
            for raw_src in data.get("sources") or []:
                if not isinstance(raw_src, dict) or raw_src.get("isWeb"):
                    continue
                source_id = _extract_canonical_source_id(raw_src)
                if source_id and source_id not in seen:
                    seen.add(source_id)
                    retrieved_sources.append(source_id)

        input_tokens, output_tokens = _extract_token_usage(data)
        return AdapterResponse(
            answer=answer,
            retrieved_sources=retrieved_sources,
            refused=refused,
            input_tokens=input_tokens,
            output_tokens=output_tokens,
        )

    def answer(
        self, question: str, *, filters: dict[str, Any] | None = None
    ) -> AdapterResponse:
        payload = self._build_payload(question, filters)
        raw = (
            self._call_http(payload)
            if self.endpoint
            else self._call_node_bridge(payload)
        )
        return self._parse_response(raw)

    def answer_case(self, case: EvalCase) -> AdapterResponse:
        return self.answer(case.question, filters=case.filters or None)

    def close(self) -> None:
        proc = self._proc
        self._proc = None
        if proc is None:
            return
        try:
            if proc.stdin and not proc.stdin.closed:
                proc.stdin.close()
        except OSError:
            pass
        if proc.poll() is None:
            proc.terminate()
            try:
                proc.wait(timeout=3)
            except subprocess.TimeoutExpired:
                proc.kill()
