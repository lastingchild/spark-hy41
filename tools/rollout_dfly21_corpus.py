#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Target-Aligned High-Think + Bilingual Prose + Code Replay Rollout Collector for DFly2.1 CPT.

Generates on-policy / live-target training trajectories from `Hy4.1-flash` (`scripts/tp2.sh`
OpenAI-compatible endpoint) at the exact production sampling point (`temperature=0.9`,
`top_p=1.0`) across the four domains required to raise `prose` and `<think>` acceptance
without regressing `structured` (`7.86 tok/step`) or `code` (`4.61 tok/step`):

  1. `ko_prose`           (default 35%): Korean free-form essays, analysis, storytelling, dialogue
  2. `en_prose`           (default 25%): English essays, creative prose, architectural critiques
  3. `reasoning_math_swe` (default 25%): High-entropy `<think>` SWE, CUDA/systems, math proofs
  4. `code_structured`    (default 15%): JSON schemas, SQL, Python/C++/CUDA code replay guard

Follows Tencent AngelSpec Table 6 (`arXiv:2607.25852v1`) & `pierrelouisdelx`'s `hb12_angelspec`
recipe by mixing `High-think` (`enable_thinking=True, reasoning_effort="high"`, default 65%)
and `no_think` (`enable_thinking=False, reasoning_effort="no_think"`, default 35%), while
preserving `<think>...</think>` reasoning spans and exact prompt/response token IDs.

Examples:
  # 1) Offline zero-server conversion from repo's 80-rollout own-answer corpus (smoke test):
  python3 tools/rollout_dfly21_corpus.py \\
      --from-own-corpus docs/hy41_own_answers_corpus.json \\
      --tokenizer /models/hy41 \\
      --output /tmp/dfly21_smoke_rollouts.jsonl

  # 2) Live 2,400-rollout collection against running 2x DGX Spark TP=2 server:
  python3 tools/rollout_dfly21_corpus.py \\
      --base-url http://192.168.0.107:8100 \\
      --model Hy4.1-flash \\
      --num-prompts 2400 \\
      --high-think-ratio 0.65 \\
      --temperature 0.9 --top-p 1.0 \\
      --max-tokens 2048 --concurrency 8 \\
      --output ~/datasets/hy41_dfly21_rollouts.jsonl
"""

from __future__ import annotations

import argparse
from collections import Counter
import concurrent.futures
import hashlib
import json
import os
from pathlib import Path
import random
import sys
import threading
import time
from typing import Any
import urllib.error
import urllib.request

USER_AGENT = (
    "Mozilla/5.0 (compatible; Google-Agent; "
    "+https://developers.google.com/crawling/docs/crawlers-fetchers/google-agent)"
)

DEFAULT_DOMAIN_WEIGHTS: dict[str, float] = {
    "ko_prose": 0.35,
    "en_prose": 0.25,
    "reasoning_math_swe": 0.25,
    "code_structured": 0.15,
}


# -----------------------------------------------------------------------------
# Stratified Bilingual + Reasoning + Code Seed Bank & Combinatorial Expander
# -----------------------------------------------------------------------------

_KO_PROSE_TOPICS: tuple[str, ...] = (
    "도심 속 작은 독립서점이 디지털 시대에 살아남는 방식과 공간의 감각",
    "비 오는 가을 저녁 한강 다리를 건너며 떠올린 기억과 시간의 결",
    "한국 현대 에세이에서 구어체 리듬과 문어체 여백이 만들어내는 설득력",
    "오래된 제조 공장이 복합 문화 공간으로 재생될 때 잃어버리는 것과 얻는 것",
    "원격 근무와 비동기 협업이 엔지니어링 조직의 암묵지 전수에 미치는 영향",
    "소규모 팀이 거대 플랫폼과 경쟁할 때 제품 철학을 지키는 현실적인 전략",
    "지역 소멸 시대에 로컬 철도와 간이역이 지닌 사회·문화적 의미",
    "새벽 시장 상인들의 대화 속에서 발견하는 생활 경제의 온도와 리듬",
    "종이 노트와 만년필을 고집하는 습관이 사고의 속도를 늦추며 주는 유익",
    "기후 변화로 달라진 한반도의 사계절 풍경과 식탁 위 제철 식재료의 변화",
    "인공지능 번역기가 매끄럽게 옮기지 못하는 한국어 조사와 어미의 미묘한 뉘앙스",
    "장인 정신과 빠른 반복 출시 사이에서 균형을 잡아야 하는 하드웨어 스타트업의 고민",
    "밤기차 창밖에 스치는 지방 소도시의 불빛을 보며 느끼는 낯섦과 위안",
    "복잡한 기술 개념을 비전공자 독자에게 비유 없이 명료하게 설명하는 글쓰기 원칙",
    "오래된 아파트 단지의 재건축을 둘러싼 세대 간 기억의 충돌과 공존",
    "음악 공연장의 잔향과 건축 구조가 청중의 몰입감에 미치는 미학적 효과",
)

_KO_PROSE_STYLES: tuple[str, ...] = (
    "구체적인 장면 묘사와 감각적인 문장 리듬을 살려 자연스러운 한국어 산문으로 깊이 있게 서술해 주세요.",
    "단락마다 호흡을 달리하며 상투적인 요약 헤더 없이 매끄러운 에세이 문체로 작성해 주세요.",
    "현실적인 사례와 섬세한 심리·풍경 묘사를 엮어 문학적이면서도 명료한 산문으로 풀어내 주세요.",
    "독자와 차분히 대화하듯 자연스러운 구어적 울림과 정교한 어휘 선택을 조화시켜 써 주세요.",
)

_EN_PROSE_TOPICS: tuple[str, ...] = (
    "the quiet architecture of coastal train stations off-season and how transit spaces shape memory",
    "why hand-written marginalia in borrowed books creates an asynchronous conversation across decades",
    "the tension between culinary tradition and climate-driven ingredient shifts in regional kitchens",
    "how small engineering teams preserve craft and taste while scaling distributed infrastructure",
    "the sensory contrast between nocturnal urban street markets and early-morning harbor auctions",
    "why certain technical essays endure for thirty years while framework tutorials age in six months",
    "the subtle psychology of pacing, silence, and room acoustics in live chamber music",
    "rethinking neighborhood public libraries as civic workshops in an era of ubiquitous screens",
    "how maritime navigation metaphors quietly shaped the vocabulary of modern software systems",
    "the craft of restoring mechanical watches in a world saturated by disposable electronics",
    "what urban pocket parks reveal about informal social trust and pedestrian rhythm",
    "how translation choices reshape humor, ambiguity, and cadence in contemporary fiction",
)

_EN_PROSE_STYLES: tuple[str, ...] = (
    "Write in vivid, flowing literary prose without bullet lists or rigid section headers, varying sentence cadence naturally.",
    "Explore concrete textures, subtle trade-offs, and human detail in cohesive narrative paragraphs.",
    "Adopt a reflective, perceptive essayist's voice with crisp imagery and zero filler clichés.",
    "Weave observation and analytical insight into smooth, uninterrupted long-form paragraphs.",
)

_REASONING_PROMPTS: tuple[str, ...] = (
    "2대의 GB10 (128GB UMA, 273 GB/s 메모리 대역폭, 200GbE ConnectX-7 RoCE) 노드에서 TP=2로 220B MoE(활성 10B, 512 experts top-16) 모델을 서빙할 때, M=1..8 디코드 구간과 M=4096 프리필 구간 각각의 병목(DRAM 대역폭, RoCE 지연, 커널 런치 오버헤드)을 정량적으로 분해하고 최적 커널 설계 전략을 단계별로 도출해 줘.",
    "Speculative decoding에서 타깃 분포 P_T와 드래프터 분포 Q_T 사이의 Total Variation 거리가 alpha = 1 - TV(P_T, Q_T)와 정확히 일치함을 수학적으로 증명하고, T=0.9 자유 산문에서 Forward KL 단독 학습이 꼬리 분포 분산 과대추정(mode-covering)을 일으키는 이유와 하이브리드 LK 손실이 이를 완화하는 메커니즘을 유도해 줘.",
    "Design a lock-free or zero-CPU-sync 2-chance CLOCK-LRU expert cache in CUDA Graph mode where at most 1 top-weight cold miss stalls the main stream while secondary misses promote asynchronously on a background stream. Prove why deadlock and stale-version hazards cannot occur across graph replays.",
    "길이가 N <= 200,000인 정수 배열과 쿼리 Q <= 200,000개가 주어질 때, 구간 [L, R]의 부분배열 중 서로 다른 원소 개수가 정확히 K개 이하이면서 합이 최대인 부분구간을 찾는 알고리듬의 시간·공간 복잡도 한계를 분석하고 가능한 준선형 또는 오프라인 분할정복 해법을 엄밀히 검토해 줘.",
    "CUDA SM121 아키텍처에서 FP8 per-token-per-channel (PTPC) W8A16 GEMV 커널을 작성할 때 레지스터 스필(STACK=0, LOCAL=0)을 보장하면서도 24 MiB L2 persisting window와 sub-warp butterfly reduction을 결합해 대역폭 효율 88% 이상을 달성하는 타일 크기와 스레드 매핑을 계산해 줘.",
    "In a 2-rank Tensor-Parallel vocab-sharded language model (V = 120,832 -> 60,416/rank), derive how to compute exact full-vocabulary temperature-scaled Gumbel-Max sampling AND exact end-to-end Total Variation overlap sum_v min(P(v), Q(v)) exchanging O(1) scalars per token row instead of AllGathering 120,832 floats, and verify gradient exactness.",
    "비동기 분산 합의 시스템에서 네트워크 파티션 복구 직후 리더 임대(lease) 시계 오차가 최대 delta ms일 때, 직렬성(strict serializability)을 깨뜨리지 않고 읽기 전용 쿼리를 로컬 처리하기 위한 최소 대기 조건과 반례를 논리적으로 검증해 줘.",
    "Derive the closed-form Newton-Schulz quintic iteration polynomial p(x) = a*x + b*x^3 + c*x^5 around singular values in (0, 1] and explain why orthogonalizing concatenated multi-head attention query projections [H*d_k, r_q] mixes head subspaces unless reshaped head-wise to [H, d_k, r_q].",
)

_CODE_STRUCTURED_PROMPTS: tuple[str, ...] = (
    "다음 요구사항을 만족하는 Python 3.12 비동기 배치 스케줄러 모듈을 작성해 줘: 우선순위 큐, 토큰 버킷 속도 제한, 지수 백오프 재시도, 우아한 종료(graceful shutdown), 그리고 단위 테스트 포함.",
    "Write a zero-dependency C++20 header implementing a cache-line-aligned MPMC ring buffer with acquire/release atomics, bounded backpressure, and a deterministic multi-thread stress test.",
    "출력은 오직 유효한 JSON 객체 하나만 반환해 줘. 한국과 글로벌 클라우드 GPU 인스턴스 6종의 스펙 비교 스키마(`instances`: id, arch, hbm_gb, mem_bw_gbps, interconnect_gbps, fp8_tflops, ideal_workloads 배열)와 요약 메타데이터(`schema_version`, `generated_for`)를 정교하게 채워 줘.",
    "Write a production PostgreSQL schema and window-function analytical query suite for tracking speculative decoding telemetry (`step_id`, `concurrency`, `temperature`, `draft_len`, `accepted_len`, `itl_ms`, `domain`), computing p50/p95 ITL, per-slot survival curves, and rolling 15-minute regressions.",
    "PyTorch와 Triton을 사용해 `[B, H, D]` 입력에 대해 RMSNorm과 SwiGLU 게이트 곱셈을 단일 패스로 융합하는 순방향·역방향 커널과 `torch.autograd.gradcheck` 검증 코드를 작성해 줘.",
    "Return strictly a valid JSON specification defining a 7-step CI quality gate pipeline (`stages`, `thresholds`, `rollback_policy`, `artifacts`, `alert_routing`) for an NVFP4 TP=2 LLM inference cluster.",
)


def hy41_thinking_kwargs(thinking_mode: str) -> dict[str, Any]:
    if thinking_mode == "high":
        return {"enable_thinking": True, "reasoning_effort": "high"}
    if thinking_mode == "no_think":
        return {"enable_thinking": False, "reasoning_effort": "no_think"}
    raise ValueError(f"Unsupported Hy4.1-flash thinking_mode={thinking_mode!r}; use 'high' or 'no_think'")


def parse_domain_weights(spec: str) -> dict[str, float]:
    out: dict[str, float] = {}
    for part in spec.split(","):
        part = part.strip()
        if not part:
            continue
        k, sep, v = part.partition("=")
        if not sep:
            raise ValueError(f"Invalid domain weight entry {part!r}; expected domain=weight")
        out[k.strip()] = float(v.strip())
    total = sum(out.values())
    if total <= 0:
        raise ValueError("Domain weights must sum to > 0")
    return {k: v / total for k, v in out.items()}


def build_stratified_prompts(
    num_prompts: int,
    domain_weights: dict[str, float],
    high_think_ratio: float,
    seed: int,
) -> list[dict[str, Any]]:
    rng = random.Random(seed)
    domains = list(domain_weights.keys())
    weights = [domain_weights[d] for d in domains]

    records: list[dict[str, Any]] = []
    for idx in range(num_prompts):
        domain = rng.choices(domains, weights=weights, k=1)[0]
        # Reasoning prompts default strongly toward High-think; structured/code mixes both.
        if domain == "reasoning_math_swe":
            p_high = max(high_think_ratio, 0.85)
        elif domain == "code_structured":
            p_high = min(high_think_ratio, 0.45)
        else:
            p_high = high_think_ratio
        thinking_mode = "high" if rng.random() < p_high else "no_think"

        if domain == "ko_prose":
            topic = _KO_PROSE_TOPICS[idx % len(_KO_PROSE_TOPICS)]
            style = _KO_PROSE_STYLES[(idx // len(_KO_PROSE_TOPICS) + rng.randrange(len(_KO_PROSE_STYLES))) % len(_KO_PROSE_STYLES)]
            perspective = (
                "특히 일상적인 디테일에서 출발해 넓은 통찰로 자연스럽게 확장해 주세요."
                if (idx % 2 == 0)
                else "찬반 도식이나 번호 매기기를 피하고 문단 사이의 유기적인 전환에 집중해 주세요."
            )
            prompt = f"주제: {topic}\n\n{style} {perspective} (분량: 공백 포함 1,200~2,000자 내외)"
        elif domain == "en_prose":
            topic = _EN_PROSE_TOPICS[idx % len(_EN_PROSE_TOPICS)]
            style = _EN_PROSE_STYLES[(idx // len(_EN_PROSE_TOPICS) + rng.randrange(len(_EN_PROSE_STYLES))) % len(_EN_PROSE_STYLES)]
            angle = (
                "Anchor the reflection in concrete physical details before widening the lens."
                if (idx % 2 == 0)
                else "Balance subtlety and clarity, letting transitions emerge organically."
            )
            prompt = f"Write a thoughtful 500-to-900-word essay on {topic}. {style} {angle}"
        elif domain == "reasoning_math_swe":
            base = _REASONING_PROMPTS[idx % len(_REASONING_PROMPTS)]
            variant = (
                "\n경계 조건과 수치 예시(메모리 바이트, 연산량, 지연 시간)를 함께 검증해 줘."
                if any("\uac00" <= ch <= "\ud7a3" for ch in base)
                else "\nInclude concrete numerical bounds, edge-case checks, and step-by-step verification."
            )
            prompt = base + (variant if idx >= len(_REASONING_PROMPTS) else "")
        else:
            base = _CODE_STRUCTURED_PROMPTS[idx % len(_CODE_STRUCTURED_PROMPTS)]
            extra = (
                "\n타입 힌트와 예외 처리를 엄밀하게 포함해 줘."
                if any("\uac00" <= ch <= "\ud7a3" for ch in base)
                else "\nEnsure strict edge-case handling and clean idiomatic types."
            )
            prompt = base + (extra if idx >= len(_CODE_STRUCTURED_PROMPTS) else "")

        pid = hashlib.sha256(f"{domain}:{thinking_mode}:{idx}:{prompt}".encode("utf-8")).hexdigest()[:16]
        records.append(
            {
                "prompt_id": pid,
                "domain": domain,
                "thinking_mode": thinking_mode,
                "messages": [{"role": "user", "content": prompt}],
            }
        )
    return records


def load_external_prompts(
    jsonl_path: Path,
    limit: int,
    high_think_ratio: float,
    seed: int,
) -> list[dict[str, Any]]:
    rng = random.Random(seed)
    out: list[dict[str, Any]] = []
    with jsonl_path.open("r", encoding="utf-8") as f:
        for line_no, raw in enumerate(f, start=1):
            raw = raw.strip()
            if not raw:
                continue
            obj = json.loads(raw)
            msgs = obj.get("messages") or obj.get("conversations")
            if not msgs and isinstance(obj.get("prompt"), str):
                msgs = [{"role": "user", "content": obj["prompt"]}]
            if not isinstance(msgs, list) or not msgs:
                continue
            norm_msgs: list[dict[str, str]] = []
            for m in msgs:
                role = str(m.get("role") or m.get("from") or "user").lower()
                if role in ("human", "user"):
                    role = "user"
                elif role in ("gpt", "assistant", "model"):
                    role = "assistant"
                elif role == "system":
                    role = "system"
                content = str(m.get("content") or m.get("value") or "")
                if role in ("system", "user") or (role == "assistant" and norm_msgs and norm_msgs[-1]["role"] == "user"):
                    norm_msgs.append({"role": role, "content": content})
            # Keep up through the last user turn as prompt context
            while norm_msgs and norm_msgs[-1]["role"] == "assistant":
                norm_msgs.pop()
            if not norm_msgs:
                continue
            domain = str(obj.get("domain") or "custom")
            tmode = str(obj.get("thinking_mode") or ("high" if rng.random() < high_think_ratio else "no_think"))
            if tmode not in ("high", "no_think"):
                tmode = "high" if rng.random() < high_think_ratio else "no_think"
            pid = str(
                obj.get("prompt_id")
                or hashlib.sha256(
                    f"ext:{line_no}:{tmode}:{json.dumps(norm_msgs, ensure_ascii=False)}".encode("utf-8")
                ).hexdigest()[:16]
            )
            out.append(
                {
                    "prompt_id": pid,
                    "domain": domain,
                    "thinking_mode": tmode,
                    "messages": norm_msgs,
                }
            )
            if 0 < limit <= len(out):
                break
    return out


class LocalOrRemoteTokenizer:
    """Reconstructs exact prompt + `<think>...</think>` response token IDs when server omits them."""

    def __init__(self, tokenizer_path: str | None, base_url: str | None, model: str | None) -> None:
        self.base_url = base_url.rstrip("/") if base_url else None
        self.model = model
        self._hf_tok = None
        self._lock = threading.Lock()
        if tokenizer_path:
            from transformers import AutoTokenizer

            self._hf_tok = AutoTokenizer.from_pretrained(tokenizer_path, trust_remote_code=True)

    def encode_chat_turn(
        self,
        messages: list[dict[str, str]],
        assistant_full_text: str,
        thinking_mode: str,
    ) -> tuple[list[int], list[int]]:
        tkwargs = hy41_thinking_kwargs(thinking_mode)
        if self._hf_tok is not None:
            with self._lock:
                try:
                    prompt_ids = list(
                        self._hf_tok.apply_chat_template(
                            messages,
                            tokenize=True,
                            add_generation_prompt=True,
                            **tkwargs,
                        )
                    )
                except TypeError:
                    prompt_ids = list(
                        self._hf_tok.apply_chat_template(
                            messages,
                            tokenize=True,
                            add_generation_prompt=True,
                        )
                    )
                resp_ids = list(self._hf_tok.encode(assistant_full_text, add_special_tokens=False))
                eos_id = getattr(self._hf_tok, "eos_token_id", None)
                if isinstance(eos_id, int) and (not resp_ids or resp_ids[-1] != eos_id):
                    resp_ids.append(eos_id)
                return [int(x) for x in prompt_ids], [int(x) for x in resp_ids]

        if self.base_url and self.model:
            p_payload = {
                "model": self.model,
                "messages": messages,
                "add_generation_prompt": True,
                "chat_template_kwargs": tkwargs,
            }
            p_resp = _http_post_json(f"{self.base_url}/tokenize", p_payload, timeout=60.0)
            prompt_ids = [int(x) for x in p_resp["tokens"]]
            r_payload = {
                "model": self.model,
                "prompt": assistant_full_text,
                "add_special_tokens": False,
            }
            r_resp = _http_post_json(f"{self.base_url}/tokenize", r_payload, timeout=60.0)
            resp_ids = [int(x) for x in r_resp["tokens"]]
            return prompt_ids, resp_ids

        raise RuntimeError(
            "Neither server `return_token_ids`, `--tokenizer`, nor `/tokenize` endpoint available."
        )

    def encode_plain_text(self, text: str) -> list[int]:
        if self._hf_tok is not None:
            with self._lock:
                return [int(x) for x in self._hf_tok.encode(text, add_special_tokens=False)]
        if self.base_url and self.model:
            resp = _http_post_json(
                f"{self.base_url}/tokenize",
                {"model": self.model, "prompt": text, "add_special_tokens": False},
                timeout=60.0,
            )
            return [int(x) for x in resp["tokens"]]
        # Deterministic byte-level fallback ONLY for offline unit-test smoke without HF weights
        return [int(b) + 256 for b in text.encode("utf-8")]


def _http_post_json(url: str, payload: dict[str, Any], timeout: float = 300.0) -> dict[str, Any]:
    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={
            "Content-Type": "application/json",
            "User-Agent": USER_AGENT,
        },
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def reconstruct_assistant_text(message: dict[str, Any]) -> tuple[str, str, str]:
    content = str(message.get("content") or "")
    reasoning = str(message.get("reasoning_content") or message.get("reasoning") or "")
    if reasoning and "<think>" not in content:
        full_text = f"<think>{reasoning}</think>{content}"
    else:
        full_text = content
    return full_text, reasoning, content


def collect_one_rollout(
    item: dict[str, Any],
    *,
    base_url: str,
    model: str,
    temperature: float,
    top_p: float,
    max_tokens: int,
    request_timeout: float,
    tok_helper: LocalOrRemoteTokenizer,
) -> dict[str, Any]:
    t0 = time.monotonic()
    tkwargs = hy41_thinking_kwargs(item["thinking_mode"])
    payload: dict[str, Any] = {
        "model": model,
        "messages": item["messages"],
        "temperature": float(temperature),
        "top_p": float(top_p),
        "max_tokens": int(max_tokens),
        "stream": False,
        "return_token_ids": True,
        "chat_template_kwargs": tkwargs,
    }
    url = f"{base_url.rstrip('/')}/v1/chat/completions"
    try:
        resp = _http_post_json(url, payload, timeout=request_timeout)
    except urllib.error.HTTPError as exc:
        # Retry once without `return_token_ids` if an older proxy rejects the extra field
        if exc.code == 400:
            payload.pop("return_token_ids", None)
            resp = _http_post_json(url, payload, timeout=request_timeout)
        else:
            raise

    choice = (resp.get("choices") or [{}])[0]
    msg = choice.get("message") or {}
    full_text, reasoning_text, answer_text = reconstruct_assistant_text(msg)

    prompt_ids = resp.get("prompt_token_ids") or choice.get("prompt_token_ids")
    resp_ids = choice.get("token_ids")
    if isinstance(prompt_ids, list) and isinstance(resp_ids, list) and prompt_ids and resp_ids:
        p_ids = [int(x) for x in prompt_ids]
        r_ids = [int(x) for x in resp_ids]
    else:
        p_ids, r_ids = tok_helper.encode_chat_turn(
            item["messages"], full_text, item["thinking_mode"]
        )

    elapsed = time.monotonic() - t0
    return {
        "schema": "hy41_dfly21_rollout_v1",
        "prompt_id": item["prompt_id"],
        "domain": item["domain"],
        "thinking_mode": item["thinking_mode"],
        "temperature": float(temperature),
        "top_p": float(top_p),
        "finish_reason": choice.get("finish_reason"),
        "prompt_len": len(p_ids),
        "response_len": len(r_ids),
        "total_len": len(p_ids) + len(r_ids),
        "has_think_span": bool(reasoning_text or "<think>" in full_text),
        "elapsed_s": round(elapsed, 3),
        "token_ids": p_ids + r_ids,
        "messages": item["messages"],
        "assistant_text": full_text,
    }


def convert_own_answers_corpus(
    corpus_path: Path,
    output_path: Path,
    tok_helper: LocalOrRemoteTokenizer,
    min_response_tokens: int,
) -> int:
    doc = json.loads(corpus_path.read_text(encoding="utf-8"))
    raw_items: list[tuple[str, Any]] = []
    if isinstance(doc, dict):
        for bucket in ("short", "long_32k", "items", "rollouts"):
            val = doc.get(bucket)
            if isinstance(val, list):
                for entry in val:
                    raw_items.append((bucket, entry))
    elif isinstance(doc, list):
        for entry in doc:
            raw_items.append(("corpus", entry))

    skip_default = int(doc.get("skip_tokens", 64)) if isinstance(doc, dict) else 64
    output_path.parent.mkdir(parents=True, exist_ok=True)
    written = 0
    with output_path.open("w", encoding="utf-8") as out_f:
        for idx, (bucket, entry) in enumerate(raw_items):
            if isinstance(entry, str):
                text = entry
                p_len = skip_default
                domain = bucket
                tmode = "high" if "<think>" in text else "no_think"
            elif isinstance(entry, dict):
                domain = str(entry.get("domain") or entry.get("category") or bucket)
                tmode = "high" if (entry.get("thinking") or entry.get("think") or "<think>" in str(entry.get("text", ""))) else "no_think"
                if isinstance(entry.get("token_ids"), list):
                    t_ids = [int(x) for x in entry["token_ids"]]
                    p_len = int(entry.get("prompt_len", min(skip_default, max(1, len(t_ids) // 4))))
                    if len(t_ids) - p_len < min_response_tokens:
                        continue
                    rec = {
                        "schema": "hy41_dfly21_rollout_v1",
                        "prompt_id": str(entry.get("id") or f"own_{idx:04d}"),
                        "domain": domain,
                        "thinking_mode": tmode,
                        "temperature": float(entry.get("temperature", 0.0)),
                        "top_p": float(entry.get("top_p", 1.0)),
                        "finish_reason": "stop",
                        "prompt_len": p_len,
                        "response_len": len(t_ids) - p_len,
                        "total_len": len(t_ids),
                        "has_think_span": tmode == "high",
                        "token_ids": t_ids,
                    }
                    out_f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                    written += 1
                    continue
                if isinstance(entry.get("prompt"), str) and isinstance(entry.get("answer") or entry.get("response"), str):
                    p_txt = entry["prompt"]
                    r_txt = str(entry.get("answer") or entry.get("response"))
                    p_ids = tok_helper.encode_plain_text(p_txt)
                    r_ids = tok_helper.encode_plain_text(r_txt)
                    if len(r_ids) < min_response_tokens:
                        continue
                    rec = {
                        "schema": "hy41_dfly21_rollout_v1",
                        "prompt_id": str(entry.get("id") or f"own_{idx:04d}"),
                        "domain": domain,
                        "thinking_mode": "high" if "<think>" in r_txt else tmode,
                        "temperature": float(entry.get("temperature", 0.0)),
                        "top_p": float(entry.get("top_p", 1.0)),
                        "finish_reason": "stop",
                        "prompt_len": len(p_ids),
                        "response_len": len(r_ids),
                        "total_len": len(p_ids) + len(r_ids),
                        "has_think_span": "<think>" in r_txt,
                        "token_ids": p_ids + r_ids,
                    }
                    out_f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                    written += 1
                    continue
                text = str(entry.get("text") or entry.get("content") or "")
                p_len = int(entry.get("prompt_len") or entry.get("skip_tokens") or skip_default)
            else:
                continue

            if not text:
                continue
            t_ids = tok_helper.encode_plain_text(text)
            eff_p_len = min(p_len, max(1, len(t_ids) // 4))
            if len(t_ids) - eff_p_len < min_response_tokens:
                continue
            rec = {
                "schema": "hy41_dfly21_rollout_v1",
                "prompt_id": str(entry.get("id") if isinstance(entry, dict) and entry.get("id") else f"own_{idx:04d}"),
                "domain": domain,
                "thinking_mode": tmode,
                "temperature": 0.0,
                "top_p": 1.0,
                "finish_reason": "stop",
                "prompt_len": eff_p_len,
                "response_len": len(t_ids) - eff_p_len,
                "total_len": len(t_ids),
                "has_think_span": "<think>" in text,
                "token_ids": t_ids,
            }
            out_f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            written += 1
    return written


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--base-url", default=f"http://{os.environ.get('API_HOST', '192.168.0.107')}:{os.environ.get('API_PORT', '8100')}")
    ap.add_argument("--model", default=os.environ.get("SERVED_MODEL_NAME", "Hy4.1-flash"))
    ap.add_argument("--tokenizer", default=None, help="Local HF checkpoint dir (e.g. $MODEL) for exact offline chat-template tokenization")
    ap.add_argument("--input-jsonl", type=Path, default=None, help="Optional external prompts JSONL (`messages`/`conversations`/`prompt`)")
    ap.add_argument("--from-own-corpus", type=Path, default=None, help="Offline converter from docs/hy41_own_answers_corpus.json")
    ap.add_argument("--output", type=Path, required=True, help="Output JSONL path for DFly2.1 CPT rollouts")
    ap.add_argument("--num-prompts", type=int, default=1200)
    ap.add_argument("--high-think-ratio", type=float, default=0.65, help="Fraction of prompts sampled with reasoning_effort='high' (default 0.65)")
    ap.add_argument("--domain-weights", default="ko_prose=0.35,en_prose=0.25,reasoning_math_swe=0.25,code_structured=0.15")
    ap.add_argument("--temperature", type=float, default=0.9)
    ap.add_argument("--top-p", type=float, default=1.0)
    ap.add_argument("--max-tokens", type=int, default=2048)
    ap.add_argument("--min-response-tokens", type=int, default=32)
    ap.add_argument("--concurrency", type=int, default=8)
    ap.add_argument("--request-timeout", type=float, default=360.0)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--dry-run-prompts", action="store_true", help="Write generated prompt manifest without querying server")
    args = ap.parse_args(argv)

    if not 0.0 <= args.high_think_ratio <= 1.0:
        raise ValueError("--high-think-ratio must be in [0, 1]")

    tok_helper = LocalOrRemoteTokenizer(args.tokenizer, args.base_url, args.model)

    if args.from_own_corpus is not None:
        n = convert_own_answers_corpus(
            args.from_own_corpus,
            args.output,
            tok_helper,
            args.min_response_tokens,
        )
        print(f"[ok] Converted {n} rollouts from {args.from_own_corpus} -> {args.output}")
        return 0

    dweights = parse_domain_weights(args.domain_weights)
    if args.input_jsonl is not None:
        prompts = load_external_prompts(
            args.input_jsonl, args.num_prompts, args.high_think_ratio, args.seed
        )
    else:
        prompts = build_stratified_prompts(
            args.num_prompts, dweights, args.high_think_ratio, args.seed
        )

    args.output.parent.mkdir(parents=True, exist_ok=True)
    if args.dry_run_prompts:
        with args.output.open("w", encoding="utf-8") as f:
            for item in prompts:
                f.write(json.dumps(item, ensure_ascii=False) + "\n")
        dist_dom = Counter(p["domain"] for p in prompts)
        dist_th = Counter(p["thinking_mode"] for p in prompts)
        print(
            f"[dry-run] Wrote {len(prompts)} stratified prompt specs -> {args.output} "
            f"(domains={dict(dist_dom)}, thinking={dict(dist_th)})"
        )
        return 0

    done_ids: set[str] = set()
    if args.output.is_file():
        with args.output.open("r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    done_ids.add(str(json.loads(line)["prompt_id"]))
                except Exception:
                    pass

    todo = [p for p in prompts if p["prompt_id"] not in done_ids]
    print(
        f"[rollout] target={args.base_url} model={args.model} T={args.temperature} top_p={args.top_p} "
        f"todo={len(todo)}/{len(prompts)} (resumed={len(done_ids)}) concurrency={args.concurrency}",
        flush=True,
    )
    if not todo:
        return 0

    write_lock = threading.Lock()
    kept = 0
    skipped = 0
    failed = 0
    total_resp_toks = 0
    domain_toks: Counter[str] = Counter()
    think_toks: Counter[str] = Counter()
    t_start = time.monotonic()

    with args.output.open("a", encoding="utf-8") as out_f:
        with concurrent.futures.ThreadPoolExecutor(max_workers=max(1, args.concurrency)) as pool:
            futs = {
                pool.submit(
                    collect_one_rollout,
                    item,
                    base_url=args.base_url,
                    model=args.model,
                    temperature=args.temperature,
                    top_p=args.top_p,
                    max_tokens=args.max_tokens,
                    request_timeout=args.request_timeout,
                    tok_helper=tok_helper,
                ): item
                for item in todo
            }
            for idx_done, fut in enumerate(concurrent.futures.as_completed(futs), start=1):
                item = futs[fut]
                try:
                    rec = fut.result()
                except Exception as exc:
                    failed += 1
                    print(f"[warn] prompt_id={item['prompt_id']} ({item['domain']}) failed: {exc}", file=sys.stderr, flush=True)
                    continue
                if rec["response_len"] < args.min_response_tokens:
                    skipped += 1
                    continue
                with write_lock:
                    out_f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                    out_f.flush()
                    kept += 1
                    total_resp_toks += int(rec["response_len"])
                    domain_toks[rec["domain"]] += int(rec["response_len"])
                    think_toks[rec["thinking_mode"]] += int(rec["response_len"])
                if idx_done % 20 == 0 or idx_done == len(todo):
                    dt = max(time.monotonic() - t_start, 1e-6)
                    print(
                        f"[{idx_done}/{len(todo)}] kept={kept} skipped={skipped} failed={failed} "
                        f"resp_toks={total_resp_toks:,} ({total_resp_toks / dt:.1f} tok/s) "
                        f"by_domain={dict(domain_toks)} by_think={dict(think_toks)}",
                        flush=True,
                    )

    print(
        f"[done] Saved {kept} new rollouts ({total_resp_toks:,} response tokens) -> {args.output}",
        flush=True,
    )
    return 0 if kept > 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
