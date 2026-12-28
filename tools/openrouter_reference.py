#!/usr/bin/env python3
# SPDX-License-Identifier: LicenseRef-MITNC-1.0
# SPDX-FileCopyrightText: Copyright (c) 2026 Seoul Information Evaluation Co., Ltd.
"""Tier-2 Opt-In Official OpenRouter `tencent/hy4.1-flash` Own-Answer & Greedy Agreement Tool.

Live OpenRouter endpoint facts (`python3 tools/openrouter_reference.py probe`):
  - `tencent/hy4.1-flash` on OpenRouter is served by `Tencent` (`quant="fp8"`) and `DeepInfra` (`quant="fp4"`).
  - Neither upstream exposes `logprobs`, `top_logprobs`, or `/v1/completions` `echo=true`.

How Tier 2 works (pinned strictly to `provider.only=["Tencent"], allow_fallbacks=False`):
  1. `harvest`: Queries official `tencent/hy4.1-flash` (`Tencent` upstream) at `temperature=0`
     across either the 10-prompt `basic` suite (20 calls) or the 40-prompt `expanded` suite
     (80 calls: Korean tax/accounting, English distributed systems, code, math/quant, structured
     JSON/SQL/YAML, and 2K-3K multi-clause long-context synthesis) in both `no_think` and `think`
     modes.
     Supports `--via-litellm http://192.168.0.122:4000` so the OpenRouter API key remains sealed
     inside LiteLLM's encrypted DB credential (`litellm_credential_name="openrouter"`) via an
     ephemeral `discoverable=False` deployment that is automatically deleted in `finally:`.
  2. Outputs:
     - `docs/openrouter_t0_rollouts.json`: 80 official `T=0` (`no_think` + `think`) rollouts for
       `compare-greedy` prefix/similarity/final-answer parity checks against local `spark-hy41`.
     - `docs/hy41_own_answers_corpus.json`: `spark_fidelity_corpus_v2` Teacher-Forced corpus
       rendered in `Hy4.1-flash`'s exact chat template (`<|startoftext|><|hy_User|>...`) so
       `tools/quality_gate.py fidelity` and `tf-collect` / `tf-compare` score NLL and KLD on
       official `Hy4.1-flash`'s **own generated trajectories** (matching Xylolabs' deployment-KL protocol).
  3. `compare-greedy`: Evaluates local `spark-hy41` `T=0` responses against `openrouter_t0_rollouts.json`.
"""

from __future__ import annotations

import argparse
import concurrent.futures
from difflib import SequenceMatcher
import hashlib
import json
import os
from pathlib import Path
import sys
import threading
import time
from typing import Any
import urllib.error
import urllib.request

sys.path.insert(0, str(Path(__file__).resolve().parent))
from bench_sparkdash_protocol import hy41_thinking_kwargs
from quality_gate import PROMPTS as BASIC_PROMPTS, default_api_url

OPENROUTER_BASE = "https://openrouter.ai/api/v1"
DEFAULT_LITELLM_URL = "http://192.168.0.122:4000"
DEFAULT_OR_MODEL = "tencent/hy4.1-flash"
DEFAULT_LOCAL_MODEL = "Hy4.1-flash"

# Pricing on OpenRouter `Tencent` upstream ($/token) for exact spend reporting
TENCENT_INPUT_USD_PER_M = 0.0350
TENCENT_OUTPUT_USD_PER_M = 0.1405


def _build_long_clause_doc(tag: str, clauses: int = 28) -> str:
    rows = []
    for i in range(1, clauses + 1):
        sla = "99.95%" if i != 19 else "99.50% (maintenance override)"
        ret = "30 days" if i % 7 != 0 else "90 days (audit archive)"
        cap = f"{100 + (i * 15)} million KRW"
        rows.append(
            f"Clause {i:02d} [{tag}-C{i:02d}]: Service tier availability target is {sla}; "
            f"log retention window is {ret}; liability sub-cap is {cap}; "
            f"failover recovery point objective (RPO) is <= {5 if i != 19 else 60} minutes."
        )
    return "\n".join(rows)


EXPANDED_EXTRA_PROMPTS: list[tuple[str, str]] = [
    # Korean Tax & Accounting (6 extra -> 10 total Korean domain prompts)
    (
        "ko_tax_kifrs1115",
        "K-IFRS 제1115호(고객과의 계약에서 생기는 수익)의 5단계 수익인식 모형을 단계별로 요약하고, "
        "변동대가를 거래가격에 포함할 때의 '제약(constraint)' 요건을 실무 기준으로 설명해줘.",
    ),
    (
        "ko_tax_kifrs1116",
        "K-IFRS 제1116호 리스회계에서 리스이용자의 사용권자산과 리스부채 최초 측정 구성요소를 정리하고, "
        "단기리스·소액자산리스 면제 규정을 적용할 때 법인세 세무조정 유의점을 설명해줘.",
    ),
    (
        "ko_tax_withholding",
        "거주자에게 기타소득(강연료 500만원, 필요경비율 60% 가정)을 지급할 때 원천징수세액(국세 및 지방소득세) "
        "계산 과정과 종합소득세 합산과세 선택 기준(연간 기타소득금액 300만원 기준)을 단계별로 정리해줘.",
    ),
    (
        "ko_tax_inheritance",
        "상속세 및 증여세법상 비상장주식의 보충적 평가방법에서 1주당 순손익가치와 1주당 순자산가치의 가중평균 비율(일반법인 vs 부동산과다보유법인)과 순자산가치 하한(80%) 규정을 설명해줘.",
    ),
    (
        "ko_tax_rnd_credit",
        "조세특례제한법상 일반 연구·인력개발비 세액공제에서 '당기발생액 방식'과 '증가발생액 방식' 중 유리한 방식을 선택하는 계산 구조와 최저한세 적용 여부를 중소기업과 일반기업으로 나누어 설명해줘.",
    ),
    (
        "ko_tax_vat_baddebt",
        "부가가치세법상 대손세액공제의 적용 요건, 공제 시점(확정신고), 대손금 회수 시 재납부 절차, 그리고 공급받는 자(채무자) 측의 매입세액 차감·재공제 처리를 정리해줘.",
    ),
    # English Distributed Systems & Low-Level Architecture (5 extra -> 8 total)
    (
        "en_sys_spsc",
        "Design a lock-free single-producer single-consumer (SPSC) ring buffer in C++20 atomics. "
        "State the exact memory_order required on head/tail loads and stores, and explain how false sharing is prevented.",
    ),
    (
        "en_sys_mvcc",
        "Compare Snapshot Isolation (SI) and Serializable Snapshot Isolation (SSI) in PostgreSQL. "
        "Give a concrete two-transaction write-skew schedule allowed under SI that SSI aborts.",
    ),
    (
        "en_sys_iouring",
        "Explain how Linux io_uring submission queue (SQ) and completion queue (CQ) shared ring buffers avoid syscall overhead, "
        "and clarify when IORING_SETUP_SQPOLL still requires io_uring_enter.",
    ),
    (
        "en_sys_rocev2",
        "Explain the interaction between Priority Flow Control (PFC, IEEE 802.1Qbb) and Explicit Congestion Notification (ECN / DCQCN) "
        "on a lossless 200GbE RoCEv2 fabric, and describe how PFC pause storms occur.",
    ),
    (
        "en_sys_lsm_btree",
        "Compare write amplification, read amplification, and space amplification between a leveled LSM-tree (RocksDB) "
        "and a copy-on-write B-tree (LMDB) under random 512-byte point updates.",
    ),
    # Code Generation (5 extra -> 8 total)
    (
        "code_segtree",
        "Write a self-contained Python class `SegmentTree` supporting O(log n) point update and range sum query `[l, r)` iteratively (no recursion). Output only valid Python code.",
    ),
    (
        "code_ts_debounce",
        "Write a TypeScript generic function `debounceAsync<Args extends unknown[], R>` that debounces an async function, "
        "cancels superseded timers, and exposes `.cancel()`. Output only TypeScript code.",
    ),
    (
        "code_rust_dijkstra",
        "Write a clean Rust function `shortest_path(n: usize, edges: &[(usize, usize, u64)], src: usize) -> Vec<Option<u64>>` "
        "using `std::collections::BinaryHeap` and `Reverse`. Output only Rust code.",
    ),
    (
        "code_cuda_softmax",
        "Write a CUDA C++ `__device__` function computing warp-level online softmax (`max` and `sum` reduction across 32 lanes via `__shfl_xor_sync`) for one float per thread. Output only CUDA C++ code.",
    ),
    (
        "code_sql_cohort",
        "Write a PostgreSQL query using CTEs and window functions to compute monthly customer retention cohorts (month 0, month 1, month 2 retention %) from `orders(user_id, paid_at, amount_krw)`.",
    ),
    # Mathematics & Quantitative Finance (6 prompts)
    (
        "math_harmonic_speed",
        "A delivery truck drives 180 km uphill at 45 km/h, 180 km flat at 90 km/h, and 180 km downhill at 60 km/h. "
        "Compute the exact total time and overall average speed in km/h.",
    ),
    (
        "math_mod_exp",
        "Compute the last two digits of 17^256 (i.e., 17^256 mod 100) using Euler's totient theorem or Carmichael's function. Show each step clearly.",
    ),
    (
        "math_bond_price",
        "A 3-year annual-coupon bond has face value 10,000, coupon rate 4% paid annually, and yield-to-maturity 6% compounded annually. "
        "Compute its exact present value rounded to 2 decimal places and its Macaulay duration in years.",
    ),
    (
        "math_bayes_test",
        "A rare condition affects 0.5% of a population. A diagnostic test has 99% sensitivity (true positive rate) and 98% specificity (true negative rate). "
        "If one randomly tested person tests positive, what is the exact posterior probability they have the condition?",
    ),
    (
        "math_linalg_eigen",
        "Find all eigenvalues and corresponding unit eigenvectors of the symmetric 2x2 matrix A = [[5, 2], [2, 2]], and verify trace(A) and det(A).",
    ),
    (
        "math_dp_coins",
        "How many distinct unordered combinations of coins from denominations {1, 2, 5, 10} sum to exactly 20? Show the dynamic programming table or recurrence.",
    ),
    # Multilingual & Structured Output (4 prompts)
    (
        "struct_json_invoice",
        "다음 거래 메모에서 핵심 항목을 추출해 유효한 JSON 객체 하나만 출력해줘(설명 없이 JSON만): "
        "'공급자 (주)실버브릭(사업자번호 214-88-01923)은 2026-12-15 공급받는자 성지회계법인에 서버 유지보수 용역을 공급가액 12,500,000원(부가세 별도 10%)에 제공하고 전자세금계산서를 발행함. 결제기한 2026-12-31.' "
        "필수 키: supplier_name, supplier_biz_no, buyer_name, issue_date, due_date, supply_amount, vat_amount, total_amount.",
    ),
    (
        "struct_bizno_checksum",
        "대한민국 10자리 사업자등록번호(`XXX-XX-XXXXX`)의 가중치 `[1,3,7,1,3,7,1,3,5]` 체크섬 검증 알고리즘을 설명하고, 이를 검증하는 간결한 Python 함수 `is_valid_kr_bizno(s: str) -> bool`을 작성해줘.",
    ),
    (
        "struct_k8s_netpol",
        "Write a valid Kubernetes `NetworkPolicy` YAML in namespace `prod-api` that denies all ingress by default to pods with `app: ledger`, "
        "allowing TCP port 8443 only from pods with `role: gateway` in namespace `ingress-system`.",
    ),
    (
        "struct_term_trilingual",
        "Compare the exact accounting meaning and subtle legal/reporting distinctions of '충당부채 / 우발부채', "
        "English IFRS 'Provisions / Contingent Liabilities' (IAS 37), and Chinese CAS '预计负债 / 或有负债'.",
    ),
    # Long-Context Multi-Clause Audit (>1.5K-2.5K tokens each -> exercises SWA>512 + Sparse MLA + IndexPool + Engram!)
    (
        "long_sla_audit_1",
        "Audit the 28-clause service agreement below. Identify the exact clause number(s) that deviate from the standard 99.95% availability or <= 5 minute RPO, "
        "list every clause with a 90-day retention window, and compute the sum of liability sub-caps for Clauses 01, 10, 19, and 28.\n\n"
        + _build_long_clause_doc("AGR-ALPHA", 28),
    ),
    (
        "long_sla_audit_2",
        "Review the disaster-recovery specification clauses below and output a concise bulleted report covering: "
        "(1) which exact clause overrides RPO to 60 minutes, (2) how many clauses specify 90-day audit archive retention, "
        "and (3) the exact difference in liability sub-cap between Clause 28 and Clause 05.\n\n"
        + _build_long_clause_doc("SPEC-BETA", 32),
    ),
    (
        "long_tax_memo_3",
        "아래 6개 사업부별 2026년 세무 검토 메모를 끝까지 읽고, (1) 손금불산입(유보) 세무조정이 발생하는 사업부 목록, "
        "(2) 연구인력개발비 세액공제 대상 금액 합계, (3) 접대비 한도초과 가능성이 언급된 사업부를 빠짐없이 정리해줘.\n\n"
        + "\n\n".join(
            f"[사업부 {i} 검토 메모] 매출 {i * 45}억원, 기계장치 취득 {i * 3}억원(내용연수 5년, 회사 계상 상각기간 {3 if i in (2, 5) else 5}년 적용으로 "
            f"{'감가상각비 한도초과 유보 발생' if i in (2, 5) else '세법상 상각범위 내 적정'}), 전담부서 연구원 인건비 {i * 12000}만원"
            f"({' (연구전담요원 요건 충족)' if i % 2 == 1 else ' (겸직 인원 포함되어 세액공제 제외)'}), "
            f"기업업무추진비 {i * 1800}만원({' - 적격증빙 미수취 450만원 포함' if i == 4 else ' - 전액 법인카드 적격증빙'})."
            for i in range(1, 7)
        )
        + "\n\n[부록 규정 요약] "
        + ("법인세법상 감가상각비는 결산조정 항목으로 상각범위액 초과분은 손금불산입 유보 처분하며, 적격증빙 없는 3만원 초과 기업업무추진비는 한도 계산 전 직부인(기타사외유출) 대상이다. " * 18),
    ),
    (
        "long_arch_review_4",
        "Read the following multi-node GPU cluster architecture notes carefully and answer: "
        "(1) What is the exact per-rank KV cache byte growth per token when 30 layers use SWA(512) and 12 layers use Sparse MLA(top-2048) + IndexPool(ratio=4)? "
        "(2) Why does enabling EP=2 at TP=2 break LatentUpProjection residual fusion? "
        "(3) Which CPU cores on a 20-core heterogeneous ARMv9 node run the RDMA proxy, worker main thread, and mesh worker?\n\n"
        + (
            "Technical Note Block: On a 20-core ARMv9 GB10 node (10 Cortex-A725 efficiency cores 0..4, 10..14 and 10 Cortex-X925 performance cores 5..9, 15..19), "
            "Cluster 1 holds cores 15..19 sharing a 16 MiB L3 slice. Pinning sparknet-proxy to CPU 19, VLLM::Worker_TP* to CPU 18, EngineCore to CPU 17, "
            "and sparknet-mesh to Cluster 0 CPU 9 prevents context-switch preemption across 84 per-step one-shot RoCE collectives. "
            "For KV memory on TP=2 with packed fp8_ds_mla (576 B/token/layer replicated MLA latent+rope cache) plus 12 Compressed IndexPool layers "
            "(ratio=4, 16 heads/rank at TP=2, 132 B per 4-token compressed state -> 528 B/token/rank across 12 layers? Wait: 12 * 113 B = 1,356 B/token/rank for IndexPool "
            "plus 12 * 576 = 6,912 B/token/rank for Sparse MLA = 8,268 B/token/rank growing past 512 tokens while the 30 SWA layers recycle within 512 tokens). "
            "Under pure TP=2 (ENABLE_EXPERT_PARALLEL=0), LatentUpProjection (1536 -> 3072) is bias-free and unquantized so it commutes with the TP sum, "
            "accumulating directly into shared_experts via residual.addmm_ before a single fused_allreduce_rms_norm. Enabling EP=2 disables _defers_allreduce and adds AllToAll. "
            * 6
        ),
    ),
]

EXPANDED_PROMPTS: list[tuple[str, str]] = list(BASIC_PROMPTS) + EXPANDED_EXTRA_PROMPTS


def get_prompt_suite(suite: str, limit: int = 0) -> list[tuple[str, str]]:
    prompts = list(EXPANDED_PROMPTS if suite == "expanded" else BASIC_PROMPTS)
    if limit > 0:
        prompts = prompts[:limit]
    return prompts


def probe_capabilities(or_model: str = DEFAULT_OR_MODEL) -> dict[str, Any]:
    slug = or_model.strip("/")
    url = f"{OPENROUTER_BASE}/models/{slug}/endpoints"
    req = urllib.request.Request(url, headers={"Accept": "application/json"}, method="GET")
    with urllib.request.urlopen(req, timeout=20) as resp:
        doc = json.loads(resp.read().decode("utf-8"))
    data = doc.get("data") or {}
    endpoints = data.get("endpoints") or []
    summary = []
    any_logprobs = False
    for ep in endpoints:
        params = sorted(ep.get("supported_parameters") or [])
        has_lp = "logprobs" in params or "top_logprobs" in params
        any_logprobs |= has_lp
        pr = ep.get("pricing") or {}
        summary.append(
            {
                "provider": ep.get("provider_name") or ep.get("name"),
                "context_length": ep.get("context_length"),
                "quantization": ep.get("quantization"),
                "input_usd_per_1m": round(float(pr.get("prompt") or 0) * 1e6, 4),
                "output_usd_per_1m": round(float(pr.get("completion") or 0) * 1e6, 4),
                "supports_logprobs": has_lp,
                "supported_parameters": params,
            }
        )
    print(f"=== OpenRouter Live Endpoint Capability Audit ({or_model}) ===")
    for row in summary:
        print(
            f"  Provider={row['provider']!r} quant={row['quantization']!r} "
            f"ctx={row['context_length']} in=${row['input_usd_per_1m']:.4f}/1M "
            f"out=${row['output_usd_per_1m']:.4f}/1M supports_logprobs={row['supports_logprobs']}"
        )
        print(f"    supported_parameters={row['supported_parameters']}")
    return {"model": or_model, "any_logprobs": any_logprobs, "endpoints": summary}


def _resolve_litellm_master_key() -> str:
    env_key = os.environ.get("LITELLM_API_KEY", "").strip()
    if env_key:
        return env_key
    candidates = [
        Path.home() / "repos" / "silver-brick" / ".venv" / "bin" / "python",
    ]
    for py in candidates:
        if py.is_file():
            import subprocess

            out = subprocess.check_output(
                [
                    str(py),
                    "-c",
                    "import keyring, sys; k = keyring.get_password('local_llm', 'api_key'); "
                    "assert k, 'missing local_llm/api_key'; sys.stdout.write(k)",
                ],
                text=True,
            ).strip()
            if out:
                return out
    import keyring  # type: ignore

    k = keyring.get_password("local_llm", "api_key")
    if not k:
        raise RuntimeError("Could not resolve LiteLLM master key (local_llm/api_key).")
    return k


class _EphemeralLiteLLMOpenRouterModel:
    """Registers an unexposed (`discoverable=False`) OpenRouter deployment in LiteLLM
    using LiteLLM's encrypted DB credential (`openrouter`) and deletes it on exit."""

    def __init__(
        self,
        litellm_url: str,
        master_key: str,
        or_model: str,
        provider_pin: str | None = "Tencent",
        credential_name: str = "openrouter",
    ) -> None:
        self.litellm_url = litellm_url.rstrip("/")
        self.master_key = master_key
        self.or_model = or_model
        self.provider_pin = provider_pin
        self.credential_name = credential_name
        self.model_alias = f"openrouter-hy41-eval-{int(time.time())}"
        self.model_db_id = f"or-hy41-eval-{int(time.time() * 1000)}"

    def _admin_post(self, path: str, body: dict[str, Any]) -> dict[str, Any]:
        req = urllib.request.Request(
            f"{self.litellm_url}{path}",
            data=json.dumps(body).encode("utf-8"),
            headers={
                "Content-Type": "application/json",
                "Authorization": f"Bearer {self.master_key}",
            },
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=30) as resp:
            return json.loads(resp.read().decode("utf-8"))

    def __enter__(self) -> str:
        litellm_params: dict[str, Any] = {
            "model": f"openrouter/{self.or_model}",
            "litellm_credential_name": self.credential_name,
        }
        if self.provider_pin:
            litellm_params["extra_body"] = {
                "provider": {"only": [self.provider_pin], "allow_fallbacks": False}
            }
        body = {
            "model_name": self.model_alias,
            "litellm_params": litellm_params,
            "model_info": {
                "id": self.model_db_id,
                "supports_reasoning": True,
                "discoverable": False,
                "max_input_tokens": 1048576,
            },
        }
        self._admin_post("/model/new", body)
        return self.model_alias

    def __exit__(self, exc_type, exc, tb) -> None:
        try:
            self._admin_post("/model/delete", {"id": self.model_db_id})
        except Exception as cleanup_err:
            print(
                f"[warn] ephemeral LiteLLM model cleanup ({self.model_db_id}): {cleanup_err}",
                file=sys.stderr,
            )


def _call_chat(
    base_url: str,
    api_key: str | None,
    model: str,
    prompt: str,
    max_tokens: int,
    thinking: bool,
    mode: str,
    timeout: int = 240,
    provider_pin: str | None = "Tencent",
    retries: int = 4,
) -> dict[str, Any]:
    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    payload: dict[str, Any] = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "temperature": 0.0,
        "max_tokens": max_tokens,
    }
    if mode == "openrouter":
        payload["reasoning"] = {"enabled": bool(thinking)}
        if provider_pin:
            payload["provider"] = {"only": [provider_pin], "allow_fallbacks": False}
    elif mode == "litellm":
        extra_body: dict[str, Any] = {"reasoning": {"enabled": bool(thinking)}}
        if provider_pin:
            extra_body["provider"] = {"only": [provider_pin], "allow_fallbacks": False}
        payload["extra_body"] = extra_body
        if not thinking:
            payload["reasoning_effort"] = "none"
        else:
            payload["reasoning_effort"] = "high"
    else:
        payload["chat_template_kwargs"] = hy41_thinking_kwargs(thinking)

    endpoint = f"{base_url.rstrip('/')}/chat/completions"
    last_err: Exception | None = None
    for attempt in range(retries):
        t0 = time.monotonic()
        try:
            req = urllib.request.Request(
                endpoint,
                data=json.dumps(payload).encode("utf-8"),
                headers=headers,
                method="POST",
            )
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                raw = json.loads(resp.read().decode("utf-8"))
            dt = round(time.monotonic() - t0, 3)
            ch = (raw.get("choices") or [{}])[0]
            msg = ch.get("message") or {}
            reasoning = (
                msg.get("reasoning")
                or msg.get("reasoning_content")
                or ""
            )
            content = msg.get("content") or ""
            usage = raw.get("usage") or {}
            return {
                "reasoning": reasoning,
                "content": content,
                "finish_reason": ch.get("finish_reason"),
                "prompt_tokens": int(usage.get("prompt_tokens") or 0),
                "completion_tokens": int(usage.get("completion_tokens") or 0),
                "elapsed_s": dt,
            }
        except urllib.error.HTTPError as exc:
            err_body = ""
            try:
                err_body = exc.read().decode("utf-8", errors="ignore")[:300]
            except Exception:
                pass
            last_err = RuntimeError(f"HTTP {exc.code}: {err_body}")
            if exc.code in (429, 500, 502, 503, 504) and attempt + 1 < retries:
                time.sleep(2.0 * (attempt + 1))
                continue
            # If LiteLLM rejected reasoning_effort="none" on an openrouter model, retry with raw extra_body only
            if exc.code == 400 and "reasoning_effort" in payload:
                payload.pop("reasoning_effort", None)
                continue
            raise last_err from exc
        except Exception as exc:
            last_err = exc
            if attempt + 1 < retries:
                time.sleep(2.0 * (attempt + 1))
                continue
            raise
    assert last_err is not None
    raise last_err


def _format_hy41_chat_turn(
    prompt: str,
    content: str,
    reasoning: str,
    thinking: bool,
    finish_reason: str | None = "stop",
) -> str:
    """Render an exact Hy4.1-flash single-turn transcript for local teacher-forced NLL/KLD scoring.

    Strictly respects `finish_reason`:
      - Never appends EOS (`<|hy_place▁holder▁no▁2|>`) when `finish_reason == 'length'`.
      - Never closes `</think>` when a `thinking=True` rollout hit `max_tokens` inside `<think>` (`content == ''`).
    Every token in the resulting string was literally emitted by official Hy4.1-flash.
    """
    is_truncated = finish_reason == "length"
    eos = "" if is_truncated else "<|hy_place▁holder▁no▁2|>"
    if thinking:
        if content:
            assistant_body = f"<think>\n{reasoning}\n</think>\n{content}{eos}"
        else:
            # Truncated inside reasoning block before </think>
            assistant_body = f"<think>\n{reasoning}"
    else:
        assistant_body = f"<think>\n\n</think>\n{content}{eos}"
    return f"<|startoftext|><|hy_User|>{prompt}<|hy_Assistant|>{assistant_body}"


def build_corpus_from_rollouts(
    rollouts_doc: dict[str, Any], out_corpus: str | Path
) -> tuple[int, int, str]:
    or_model = rollouts_doc.get("model", DEFAULT_OR_MODEL)
    provider = rollouts_doc.get("provider_pin", "Tencent")
    ordered_rollouts = rollouts_doc.get("rollouts") or []
    corpus_short: list[dict[str, Any]] = []
    corpus_long: list[dict[str, Any]] = []
    for row in ordered_rollouts:
        content = (row.get("content") or "").strip()
        reasoning = (row.get("reasoning") or "").strip()
        if not content and not reasoning:
            continue
        transcript = _format_hy41_chat_turn(
            row["prompt"],
            row.get("content") or "",
            row.get("reasoning") or "",
            thinking=bool(row["thinking"]),
            finish_reason=row.get("finish_reason"),
        )
        is_long = str(row.get("prompt_id", "")).startswith("long_")
        entry = {
            "id": row["id"],
            "bucket": "long_32k" if is_long else "short",
            "finish_reason": row.get("finish_reason"),
            "source": f"openrouter:{or_model}:{provider}",
            "text": transcript,
        }
        if is_long:
            corpus_long.append(entry)
        else:
            corpus_short.append(entry)

    corpus_doc = {
        "schema": "spark_fidelity_corpus_v2",
        "source": f"openrouter_own_answers:{or_model}:{provider}",
        "skip_tokens": 16,
        "short": corpus_short,
        "long_32k": corpus_long,
    }
    raw_c = json.dumps(corpus_doc, ensure_ascii=False, indent=2)
    Path(out_corpus).parent.mkdir(parents=True, exist_ok=True)
    Path(out_corpus).write_text(raw_c, encoding="utf-8")
    sha = hashlib.sha256(raw_c.encode("utf-8")).hexdigest()[:12]
    return len(corpus_short), len(corpus_long), sha


def harvest(args: argparse.Namespace) -> None:
    prompts = get_prompt_suite(args.suite, limit=args.limit_prompts)
    modes = [False, True] if args.thinking == "both" else [args.thinking == "true"]
    total_calls = len(prompts) * len(modes)
    est_out_toks = sum(
        len(prompts) * (args.max_tokens_think if m else args.max_tokens_nothink)
        for m in modes
    )
    est_usd = (
        (total_calls * 350 / 1e6) * TENCENT_INPUT_USD_PER_M
        + (est_out_toks / 1e6) * TENCENT_OUTPUT_USD_PER_M
    )
    if not args.confirm_paid:
        print(
            f"[DRY-RUN / PAID GUARD] Refusing to query paid OpenRouter API without --confirm-paid.\n"
            f"  Suite         : {args.suite} ({len(prompts)} prompts x {len(modes)} modes = {total_calls} calls)\n"
            f"  Provider pin  : {args.provider or 'none'}\n"
            f"  Est. ceiling  : <= {est_out_toks:,} output tokens (~${est_usd:.4f} USD)\n"
            f"  Re-run with `--confirm-paid` when explicitly approved.",
            file=sys.stderr,
        )
        raise SystemExit(2)

    existing_by_id: dict[str, dict[str, Any]] = {}
    out_rollouts_path = Path(args.out_rollouts)
    if args.resume and out_rollouts_path.is_file():
        prev_doc = json.loads(out_rollouts_path.read_text(encoding="utf-8"))
        for r in prev_doc.get("rollouts") or []:
            if r.get("id") and (r.get("content") or "").strip():
                existing_by_id[r["id"]] = r
        if existing_by_id:
            print(f"[resume] reusing {len(existing_by_id)} completed rollouts from {out_rollouts_path}")

    tasks: list[tuple[int, str, str, str, bool, int]] = []
    order_idx = 0
    for thinking in modes:
        mode_tag = "think" if thinking else "nothink"
        max_tok = args.max_tokens_think if thinking else args.max_tokens_nothink
        for pid, prompt in prompts:
            rid = f"{pid}_{mode_tag}"
            tasks.append((order_idx, rid, pid, prompt, thinking, max_tok))
            order_idx += 1

    use_litellm = bool(args.via_litellm) and not os.environ.get("OPENROUTER_API_KEY", "").strip()
    lock = threading.Lock()
    results_map: dict[str, dict[str, Any]] = dict(existing_by_id)

    def _save_progress(active_model_label: str) -> None:
        ordered = [
            results_map[rid]
            for (_idx, rid, _pid, _p, _th, _mt) in tasks
            if rid in results_map
        ]
        tot_in = sum(int(r.get("prompt_tokens") or 0) for r in ordered)
        tot_out = sum(int(r.get("completion_tokens") or 0) for r in ordered)
        spend_usd = (
            (tot_in / 1e6) * TENCENT_INPUT_USD_PER_M
            + (tot_out / 1e6) * TENCENT_OUTPUT_USD_PER_M
        )
        doc = {
            "model": args.or_model,
            "provider_pin": args.provider,
            "suite": args.suite,
            "transport": active_model_label,
            "total_rollouts": len(ordered),
            "total_prompt_tokens": tot_in,
            "total_completion_tokens": tot_out,
            "estimated_cost_usd": round(spend_usd, 6),
            "rollouts": ordered,
        }
        out_rollouts_path.parent.mkdir(parents=True, exist_ok=True)
        out_rollouts_path.write_text(
            json.dumps(doc, ensure_ascii=False, indent=2), encoding="utf-8"
        )

    def _run_all(base_url: str, api_key: str | None, target_model: str, mode: str, label: str) -> None:
        pending = [t for t in tasks if t[1] not in results_map]
        print(
            f"Harvesting {len(pending)}/{len(tasks)} rollouts via {label} "
            f"(concurrency={args.concurrency}, provider={args.provider})...",
            flush=True,
        )

        def _worker(item: tuple[int, str, str, str, bool, int]) -> None:
            idx, rid, pid, prompt, thinking, max_tok = item
            res = _call_chat(
                base_url=base_url,
                api_key=api_key,
                model=target_model,
                prompt=prompt,
                max_tokens=max_tok,
                thinking=thinking,
                mode=mode,
                timeout=args.timeout,
                provider_pin=args.provider or None,
            )
            row = {
                "id": rid,
                "prompt_id": pid,
                "thinking": thinking,
                "prompt": prompt,
                **res,
            }
            with lock:
                results_map[rid] = row
                done_n = len(results_map)
                if done_n % 5 == 0 or done_n == len(tasks):
                    _save_progress(label)
            rc = len(res["reasoning"])
            cc = len(res["content"])
            preview = (res["content"] or res["reasoning"])[:72].replace("\n", " ")
            print(
                f"  [{done_n:2d}/{len(tasks):2d} {rid:26s}] "
                f"pt={res['prompt_tokens']:4d} ct={res['completion_tokens']:4d} "
                f"rc={rc:4d} cc={cc:4d} ({res['elapsed_s']:5.2f}s) | {preview}",
                flush=True,
            )

        with concurrent.futures.ThreadPoolExecutor(max_workers=max(1, args.concurrency)) as pool:
            futs = [pool.submit(_worker, it) for it in pending]
            for f in concurrent.futures.as_completed(futs):
                f.result()
        _save_progress(label)

    t_start = time.monotonic()
    if use_litellm:
        litellm_url = args.via_litellm.rstrip("/")
        master_key = _resolve_litellm_master_key()
        with _EphemeralLiteLLMOpenRouterModel(
            litellm_url=litellm_url,
            master_key=master_key,
            or_model=args.or_model,
            provider_pin=args.provider or None,
        ) as temp_alias:
            _run_all(
                base_url=f"{litellm_url}/v1",
                api_key=master_key,
                target_model=temp_alias,
                mode="litellm",
                label=f"litellm_db_credential({litellm_url})",
            )
    else:
        api_key = os.environ.get("OPENROUTER_API_KEY", "").strip()
        if not api_key:
            raise RuntimeError(
                "Neither --via-litellm nor OPENROUTER_API_KEY is available."
            )
        _run_all(
            base_url=OPENROUTER_BASE,
            api_key=api_key,
            target_model=args.or_model,
            mode="openrouter",
            label="direct_openrouter",
        )

    ordered_rollouts = [
        results_map[rid]
        for (_idx, rid, _pid, _p, _th, _mt) in tasks
        if rid in results_map
    ]
    rollouts_doc_final = json.loads(out_rollouts_path.read_text(encoding="utf-8"))
    n_short, n_long, sha = build_corpus_from_rollouts(rollouts_doc_final, args.out_corpus)

    tot_in = sum(int(r.get("prompt_tokens") or 0) for r in ordered_rollouts)
    tot_out = sum(int(r.get("completion_tokens") or 0) for r in ordered_rollouts)
    spend_usd = (
        (tot_in / 1e6) * TENCENT_INPUT_USD_PER_M
        + (tot_out / 1e6) * TENCENT_OUTPUT_USD_PER_M
    )
    non_empty_content = sum(1 for r in ordered_rollouts if (r.get("content") or "").strip())
    think_rows = [r for r in ordered_rollouts if r["thinking"]]
    nothink_rows = [r for r in ordered_rollouts if not r["thinking"]]
    think_with_rc = sum(1 for r in think_rows if (r.get("reasoning") or "").strip())
    nothink_clean = sum(1 for r in nothink_rows if not (r.get("reasoning") or "").strip())

    print(
        f"\n=== Tier-2 Official Own-Answer Harvest Complete ({time.monotonic() - t_start:.1f}s) ==="
    )
    print(f"  Rollouts saved   : {len(ordered_rollouts)} -> {args.out_rollouts}")
    print(f"  Non-empty answer : {non_empty_content}/{len(ordered_rollouts)}")
    print(
        f"  Thinking polarity: nothink_clean={nothink_clean}/{len(nothink_rows)}, "
        f"think_with_reasoning={think_with_rc}/{len(think_rows)}"
    )
    print(
        f"  Corpus chunks    : short={n_short}, long={n_long} "
        f"(sha256={sha}) -> {args.out_corpus}"
    )
    print(
        f"  Token usage      : prompt={tot_in:,} tok, completion={tot_out:,} tok "
        f"-> actual spend=${spend_usd:.5f} USD"
    )


def _common_prefix_chars(a: str, b: str) -> int:
    n = min(len(a), len(b))
    for i in range(n):
        if a[i] != b[i]:
            return i
    return n


def compare_greedy(args: argparse.Namespace) -> None:
    ref_doc = json.loads(Path(args.rollouts).read_text(encoding="utf-8"))
    ref_rows = ref_doc["rollouts"]
    if args.limit_prompts > 0:
        ref_rows = ref_rows[: args.limit_prompts]
    local_base = f"{args.url.rstrip('/')}/v1"

    exact = 0
    sims: list[float] = []
    pref_ratios: list[float] = []
    out_rows = []

    print(
        f"=== Greedy T=0 Trajectory Comparison: Local ({args.local_model}) vs Official ({ref_doc.get('model')}), C={args.concurrency} ===",
        flush=True,
    )

    def _eval_one(row: dict[str, Any]) -> tuple[dict[str, Any], str]:
        max_tok = args.max_tokens_think if row["thinking"] else args.max_tokens_nothink
        loc = _call_chat(
            local_base,
            None,
            args.local_model,
            row["prompt"],
            max_tok,
            thinking=bool(row["thinking"]),
            mode="local",
            timeout=args.timeout,
        )
        ref_c = (row.get("content") or "").strip()
        loc_c = (loc.get("content") or "").strip()
        if not ref_c and row.get("thinking"):
            # Rollout saturated max_tokens inside <think>; compare reasoning trajectory instead
            ref_c = (row.get("reasoning") or "").strip()
            loc_c = (loc.get("reasoning") or "").strip()
        is_exact = ref_c == loc_c
        cp = _common_prefix_chars(ref_c, loc_c)
        pr = cp / max(len(ref_c), 1)
        sim = SequenceMatcher(None, ref_c, loc_c).ratio()
        rec = {
            "id": row["id"],
            "thinking": row["thinking"],
            "exact": is_exact,
            "prefix_chars": cp,
            "ref_chars": len(ref_c),
            "prefix_ratio": round(pr, 4),
            "similarity": round(sim, 4),
        }
        line = (
            f"  [{row['id']:26s}] exact={str(is_exact):5s} "
            f"prefix={cp:4d}/{len(ref_c):4d} ({pr*100:5.1f}%) sim={sim*100:5.1f}%"
        )
        return rec, line

    conc = max(1, int(getattr(args, "concurrency", 8) or 1))
    with concurrent.futures.ThreadPoolExecutor(max_workers=conc) as ex:
        for rec, line in ex.map(_eval_one, ref_rows):
            exact += int(rec["exact"])
            pref_ratios.append(rec["prefix_ratio"])
            sims.append(rec["similarity"])
            out_rows.append(rec)
            print(line, flush=True)

    n = max(len(ref_rows), 1)
    print(
        f"\nSummary: exact={exact}/{len(ref_rows)} ({exact/n*100:.1f}%), "
        f"mean_prefix_agree={sum(pref_ratios)/n*100:.1f}%, mean_similarity={sum(sims)/n*100:.1f}%"
    )
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(json.dumps(out_rows, indent=2), encoding="utf-8")


def main() -> None:
    ap = argparse.ArgumentParser(
        description="Tier-2 OpenRouter tencent/hy4.1-flash capability probe, own-answer harvester, and T=0 comparator."
    )
    sub = ap.add_subparsers(dest="cmd", required=True)

    p_probe = sub.add_parser("probe", help="Free ($0.00) public metadata check for OpenRouter logprob & pricing")
    p_probe.add_argument("--or-model", default=DEFAULT_OR_MODEL)

    p_harv = sub.add_parser("harvest", help="Opt-in (--confirm-paid) official T=0 own-answer corpus harvester")
    p_harv.add_argument("--or-model", default=DEFAULT_OR_MODEL)
    p_harv.add_argument("--provider", default="Tencent", help="Pin OpenRouter upstream provider (default: Tencent)")
    p_harv.add_argument("--suite", choices=("basic", "expanded"), default="expanded")
    p_harv.add_argument("--thinking", choices=("false", "true", "both"), default="both")
    p_harv.add_argument("--limit-prompts", type=int, default=0, help="Limit prompt count (e.g. 1 for smoke check)")
    p_harv.add_argument("--max-tokens-nothink", type=int, default=768)
    p_harv.add_argument("--max-tokens-think", type=int, default=2048)
    p_harv.add_argument("--concurrency", type=int, default=4)
    p_harv.add_argument("--timeout", type=int, default=240)
    p_harv.add_argument(
        "--via-litellm",
        default=DEFAULT_LITELLM_URL,
        help="Route through LiteLLM DB 'openrouter' credential via ephemeral model ('' to use OPENROUTER_API_KEY)",
    )
    p_harv.add_argument("--resume", action="store_true", default=True)
    p_harv.add_argument("--no-resume", dest="resume", action="store_false")
    p_harv.add_argument("--out-rollouts", default="docs/openrouter_t0_rollouts.json")
    p_harv.add_argument("--out-corpus", default="docs/hy41_own_answers_corpus.json")
    p_harv.add_argument("--confirm-paid", action="store_true")

    p_cmp = sub.add_parser("compare-greedy", help="Compare local spark-hy41 T=0 responses against harvested OpenRouter rollouts")
    p_cmp.add_argument("--rollouts", default="docs/openrouter_t0_rollouts.json")
    p_cmp.add_argument("--url", default=default_api_url())
    p_cmp.add_argument("--local-model", default=DEFAULT_LOCAL_MODEL)
    p_cmp.add_argument("--limit-prompts", type=int, default=0)
    p_cmp.add_argument("--max-tokens-nothink", type=int, default=768)
    p_cmp.add_argument("--max-tokens-think", type=int, default=2048)
    p_cmp.add_argument("--concurrency", type=int, default=8)
    p_cmp.add_argument("--timeout", type=int, default=360)
    p_cmp.add_argument("--out", default=None)

    p_reb = sub.add_parser("rebuild-corpus", help="Rebuild exact finish_reason-faithful TF corpus from saved rollouts")
    p_reb.add_argument("--rollouts", default="docs/openrouter_t0_rollouts.json")
    p_reb.add_argument("--out-corpus", default="docs/hy41_own_answers_corpus.json")

    args = ap.parse_args()
    if args.cmd == "probe":
        probe_capabilities(args.or_model)
    elif args.cmd == "harvest":
        harvest(args)
    elif args.cmd == "compare-greedy":
        compare_greedy(args)
    elif args.cmd == "rebuild-corpus":
        rdoc = json.loads(Path(args.rollouts).read_text(encoding="utf-8"))
        ns, nl, sha = build_corpus_from_rollouts(rdoc, args.out_corpus)
        print(f"Rebuilt {args.out_corpus}: short={ns}, long={nl} (total={ns+nl}, sha256={sha})")


if __name__ == "__main__":
    main()
