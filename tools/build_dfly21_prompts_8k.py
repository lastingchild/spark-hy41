#!/usr/bin/env python3
# SPDX-License-Identifier: LicenseRef-MITNC-1.0
# SPDX-FileCopyrightText: Copyright (c) 2026 Seoul Information Evaluation Co., Ltd.
"""Build a Deduplicated 8,000-Prompt Multi-Domain JSONL Manifest from Public HuggingFace Datasets.

Implements the empirically calibrated `35 : 25 : 20 : 20` (`8,000` prompts) curriculum for
`Hy4.1-flash` `DFly2.1` Sidecar Continual Pre-Training (`T = 0.9, top_p = 1.0`), yielding ~75%
English CoT / English prose / Code tokens and ~25% Korean prose / Korean-mixed CoT tokens:

  1. `reasoning_math_swe` : 2,800 prompts (35%) | EN 75% (2,100) + KO/Code-Switch 25% (700) | High-think 85%
       - EN : `open-thoughts/OpenThoughts-114k` (`default/train`)
       - KO : `FreedomIntelligence/evol-instruct-korean` (`default/train`, analytical/math/system reasoning)
  2. `en_prose`           : 2,000 prompts (25%) | EN 100% (2,000)                           | High-think 50%
       - EN : `Magpie-Align/Magpie-Pro-300K-Filtered` + `HuggingFaceH4/ultrachat_200k` (non-code prose)
  3. `code_structured`    : 1,600 prompts (20%) | EN 70% (1,120) + KO->EN CoT/Code 30% (480)| High-think 45%
       - EN : `ise-uiuc/Magicoder-OSS-Instruct-75K` (720) + `NousResearch/hermes-function-calling-v1`
              (`json_mode_singleturn` + `func_calling_singleturn`, 400)
       - KO : `FreedomIntelligence/evol-instruct-korean` (Korean coding, SQL, JSON schema, API design)
  4. `ko_prose`           : 1,600 prompts (20%) | KO 100% (1,600)                           | High-think 50%
       - KO : `FreedomIntelligence/evol-instruct-korean` (non-code explanations/essays, 800) +
              `beomi/KoAlpaca-v1.1a` (practical Korean QA/prose, 800)

Streams auto-converted Parquet shards directly from HuggingFace CDN via `pyarrow` (no `HF_TOKEN`
or `datasets` package required; falls back to `datasets-server` REST pagination if `pyarrow` is
absent), applies global normalized + 80-char-prefix deduplication, and interleaves buckets evenly
so any prefix slice (`--num-prompts 600` pilot -> `8000` full) preserves the exact 35:25:20:20 mix.
"""

from __future__ import annotations

import argparse
from collections import Counter
import concurrent.futures
import hashlib
import io
import json
import os
from pathlib import Path
import random
import re
from typing import Any
import urllib.parse
import urllib.request

USER_AGENT = (
    "Mozilla/5.0 (compatible; Google-Agent; "
    "+https://developers.google.com/crawling/docs/crawlers-fetchers/google-agent)"
)

_WS_RE = re.compile(r"\s+")
_HANGUL_RE = re.compile(r"[\uac00-\ud7a3]")
_LATIN_WORD_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_+#.-]{1,}")
_CJK_ONLY_RE = re.compile(r"[\u4e00-\u9fff]")

_CODE_MARKERS_EN = (
    "```",
    "def ",
    "class ",
    "#include",
    "function(",
    "select ",
    "create table",
    "json schema",
    "write a python",
    "write a c++",
    "write a sql",
    "implement a function",
)

_KO_CODE_KEYWORDS = (
    "코드",
    "함수",
    "구현",
    "프로그래밍",
    "스크립트",
    "파이썬",
    "python",
    "javascript",
    "typescript",
    "c++",
    "java",
    "rust",
    "golang",
    "sql",
    "쿼리",
    "json",
    "xml",
    "yaml",
    "스키마",
    "정규표현식",
    "정규식",
    "regex",
    "클래스",
    "메서드",
    "api",
    "데이터프레임",
    "배열",
    "연결 리스트",
    "이진 탐색",
    "디버깅",
    "리팩토링",
    "컴파일",
    "html",
    "css",
)

_KO_REASONING_KEYWORDS = (
    "증명",
    "유도",
    "확률",
    "경우의 수",
    "방정식",
    "부등식",
    "수열",
    "미분",
    "적분",
    "행렬",
    "복잡도",
    "최적화",
    "알고리즘",
    "추론",
    "논리",
    "모순",
    "단계별",
    "계산",
    "원리",
    "메커니즘",
    "트레이드오프",
    "아키텍처",
    "분산",
    "동시성",
    "병목",
    "비교 분석",
    "원인",
    "가설",
    "열역학",
    "양자",
    "통계",
    "회귀",
    "균형",
)


def _http_get_bytes(url: str, timeout: float = 90.0) -> bytes:
    headers = {"User-Agent": USER_AGENT}
    hf_tok = os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN")
    if hf_tok:
        headers["Authorization"] = f"Bearer {hf_tok}"
    last_err: Exception | None = None
    for attempt in range(4):
        try:
            req = urllib.request.Request(url, headers=headers)
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                chunks: list[bytes] = []
                while True:
                    blk = resp.read(1 << 18)
                    if not blk:
                        break
                    chunks.append(blk)
                return b"".join(chunks)
        except Exception as exc:
            last_err = exc
            if attempt == 3:
                raise
    assert last_err is not None
    raise last_err


def _download_file_resumable(url: str, dst: Path, timeout: float = 180.0) -> None:
    """Download large Parquet shards reliably with `curl --retry` or Python `Range` resume."""
    import http.client
    import shutil
    import subprocess
    import tempfile

    dst.parent.mkdir(parents=True, exist_ok=True)
    part_path = dst.with_suffix(dst.suffix + f".part.{os.getpid()}")
    hf_tok = os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN")

    curl_bin = shutil.which("curl")
    if curl_bin:
        cmd = [
            curl_bin,
            "-fsSL",
            "--retry",
            "5",
            "--retry-delay",
            "1",
            "--connect-timeout",
            "20",
            "--max-time",
            str(int(timeout)),
            "-A",
            USER_AGENT,
            "-o",
            str(part_path),
        ]
        if hf_tok:
            cmd.extend(["-H", f"Authorization: Bearer {hf_tok}"])
        cmd.append(url)
        res = subprocess.run(cmd, check=False)
        if res.returncode == 0 and part_path.is_file() and part_path.stat().st_size > 0:
            part_path.replace(dst)
            return
        part_path.unlink(missing_ok=True)

    # Pure-Python HTTP Range resumption fallback
    offset = part_path.stat().st_size if part_path.is_file() else 0
    for attempt in range(8):
        headers = {"User-Agent": USER_AGENT}
        if hf_tok:
            headers["Authorization"] = f"Bearer {hf_tok}"
        if offset > 0:
            headers["Range"] = f"bytes={offset}-"
        try:
            req = urllib.request.Request(url, headers=headers)
            with urllib.request.urlopen(req, timeout=60.0) as resp:
                mode = "ab" if (offset > 0 and resp.status == 206) else "wb"
                if mode == "wb":
                    offset = 0
                with part_path.open(mode) as out_f:
                    while True:
                        blk = resp.read(1 << 19)
                        if not blk:
                            break
                        out_f.write(blk)
                        offset += len(blk)
            if part_path.stat().st_size > 0:
                part_path.replace(dst)
                return
        except (http.client.IncompleteRead, TimeoutError, OSError) as exc:
            if isinstance(exc, http.client.IncompleteRead) and exc.partial:
                with part_path.open("ab" if offset > 0 else "wb") as out_f:
                    out_f.write(exc.partial)
                    offset += len(exc.partial)
            if attempt == 7:
                raise


def fetch_hf_dataset_rows(
    dataset: str,
    config: str,
    split: str,
    *,
    columns: list[str] | None = None,
    max_shards: int = 1,
    max_rows: int = 15000,
    max_rows_fallback: int = 5000,
    cache_dir: Path | None = None,
) -> list[dict[str, Any]]:
    """Fetch rows via HF Hub Parquet CDN (`pyarrow`), pruning unneeded solution columns."""
    try:
        import tempfile
        import pyarrow.parquet as pq  # type: ignore

        api_url = f"https://huggingface.co/api/datasets/{dataset}/parquet/{config}/{split}"
        shard_urls: list[str] = json.loads(_http_get_bytes(api_url, timeout=30.0).decode("utf-8"))
        selected_urls = shard_urls[: max(1, max_shards)]
        rows: list[dict[str, Any]] = []
        for idx, surl in enumerate(selected_urls):
            safe_name = re.sub(r"[^A-Za-z0-9_.-]+", "_", f"{dataset}_{config}_{split}_{idx}.parquet")
            if cache_dir is not None:
                p_file = cache_dir / safe_name
                if not (p_file.is_file() and p_file.stat().st_size > 0):
                    _download_file_resumable(surl, p_file)
                pf = pq.ParquetFile(p_file)
            else:
                with tempfile.TemporaryDirectory() as td:
                    tmp_p = Path(td) / safe_name
                    _download_file_resumable(surl, tmp_p)
                    pf = pq.ParquetFile(tmp_p)
            avail_cols = set(pf.schema_arrow.names)
            use_cols = [c for c in (columns or []) if c in avail_cols] or None
            for batch in pf.iter_batches(batch_size=4096, columns=use_cols):
                rows.extend(batch.to_pylist())
                if max_rows > 0 and len(rows) >= max_rows:
                    break
            if max_rows > 0 and len(rows) >= max_rows:
                break
        return rows
    except ImportError:
        rows = []
        offset = 0
        while len(rows) < max_rows_fallback:
            step = min(100, max_rows_fallback - len(rows))
            q_url = (
                "https://datasets-server.huggingface.co/rows?"
                f"dataset={urllib.parse.quote(dataset)}"
                f"&config={urllib.parse.quote(config)}"
                f"&split={urllib.parse.quote(split)}"
                f"&offset={offset}&length={step}"
            )
            doc = json.loads(_http_get_bytes(q_url, timeout=30.0).decode("utf-8"))
            batch = [r["row"] for r in (doc.get("rows") or []) if isinstance(r, dict) and "row" in r]
            if not batch:
                break
            rows.extend(batch)
            offset += len(batch)
            if len(batch) < step:
                break
        return rows


def _extract_first_user_and_system(row: dict[str, Any]) -> tuple[str | None, str]:
    sys_txt: str | None = None
    if isinstance(row.get("system"), str) and row["system"].strip():
        sys_txt = row["system"].strip()

    conv = row.get("conversations") or row.get("messages") or row.get("conversation")
    if isinstance(conv, list):
        for m in conv:
            if not isinstance(m, dict):
                continue
            role = str(m.get("role") or m.get("from") or "").lower()
            val = str(m.get("content") or m.get("value") or "").strip()
            if role == "system" and val and sys_txt is None:
                sys_txt = val
            elif role in ("user", "human") and val:
                return sys_txt, val

    for key in ("problem", "prompt", "instruction", "question"):
        val = row.get(key)
        if isinstance(val, str) and val.strip():
            inp = row.get("input")
            if isinstance(inp, str) and inp.strip():
                return sys_txt, f"{val.strip()}\n\n{inp.strip()}"
            return sys_txt, val.strip()
    return sys_txt, ""


def _is_clean_english(text: str, *, min_chars: int = 45, max_chars: int = 5500) -> bool:
    if not (min_chars <= len(text) <= max_chars):
        return False
    if _HANGUL_RE.search(text) or len(_CJK_ONLY_RE.findall(text)) > 4:
        return False
    ascii_letters = sum(1 for c in text if ("a" <= c.lower() <= "z"))
    return ascii_letters >= max(20, int(len(text) * 0.45))


def _is_clean_korean(text: str, *, min_chars: int = 30, max_chars: int = 4500, min_hangul: int = 10) -> bool:
    if not (min_chars <= len(text) <= max_chars):
        return False
    h_cnt = len(_HANGUL_RE.findall(text))
    if h_cnt < min_hangul:
        return False
    if len(_CJK_ONLY_RE.findall(text)) > h_cnt:
        return False
    return True


def _looks_like_en_code(text: str) -> bool:
    low = text.lower()
    return any(tok in low for tok in _CODE_MARKERS_EN)


def _classify_korean_evol_prompt(text: str) -> str:
    """Classify a Korean prompt into `'code'`, `'reasoning'`, or `'prose'`."""
    low = text.lower()
    if "```" in text or any(k in low for k in _KO_CODE_KEYWORDS):
        return "code"
    has_latin_tech = len(_LATIN_WORD_RE.findall(text)) >= 2
    has_digits_or_ops = sum(1 for c in text if c.isdigit() or c in "=<>+-*/^%") >= 4
    if any(k in low for k in _KO_REASONING_KEYWORDS) or (has_latin_tech and has_digits_or_ops):
        return "reasoning"
    return "prose"


class PromptDeduplicator:
    """Strict global SHA-256 + normalized 96-char prefix deduplicator across all buckets."""

    def __init__(self) -> None:
        self.seen_exact: set[str] = set()
        self.seen_prefix: set[str] = set()

    def try_register(self, user_text: str, system_text: str | None = None) -> bool:
        norm = _WS_RE.sub(" ", user_text).strip().lower()
        if len(norm) < 25:
            return False
        full_key = f"{(system_text or '').strip().lower()}||{norm}"
        h_exact = hashlib.sha256(full_key.encode("utf-8")).hexdigest()
        # Head + middle + tail fingerprint catches near-duplicates without dropping distinct prompts sharing an opener
        mid = len(norm) // 2
        pfx_basis = f"{(system_text or '')[-120:].lower()}||{norm[:64]}||{norm[max(0, mid - 32):mid + 32]}||{norm[-64:]}"
        h_pfx = hashlib.sha256(pfx_basis.encode("utf-8")).hexdigest()
        if h_exact in self.seen_exact or h_pfx in self.seen_prefix:
            return False
        self.seen_exact.add(h_exact)
        self.seen_prefix.add(h_pfx)
        return True


def _make_record(
    *,
    domain: str,
    lang: str,
    source: str,
    thinking_mode: str,
    user_text: str,
    system_text: str | None = None,
) -> dict[str, Any]:
    msgs: list[dict[str, str]] = []
    if system_text and system_text.strip():
        msgs.append({"role": "system", "content": system_text.strip()})
    msgs.append({"role": "user", "content": user_text.strip()})
    pid = hashlib.sha256(
        f"{domain}:{lang}:{thinking_mode}:{json.dumps(msgs, ensure_ascii=False)}".encode("utf-8")
    ).hexdigest()[:16]
    return {
        "prompt_id": pid,
        "domain": domain,
        "lang": lang,
        "source": source,
        "thinking_mode": thinking_mode,
        "messages": msgs,
    }


def _assign_thinking_modes(items: list[dict[str, Any]], high_ratio: float, rng: random.Random) -> None:
    n = len(items)
    n_high = int(round(n * high_ratio))
    flags = ["high"] * n_high + ["no_think"] * (n - n_high)
    rng.shuffle(flags)
    for item, flag in zip(items, flags):
        item["thinking_mode"] = flag


def interleave_stratified_buckets(
    buckets: dict[str, list[dict[str, Any]]],
    seed: int,
) -> list[dict[str, Any]]:
    """Interleave shuffled buckets proportionally so every prefix slice preserves the target mix."""
    rng = random.Random(seed)
    queues: dict[str, list[dict[str, Any]]] = {}
    remaining = 0
    for k, arr in buckets.items():
        copied = list(arr)
        rng.shuffle(copied)
        queues[k] = copied
        remaining += len(copied)

    totals = {k: max(1, len(v)) for k, v in queues.items()}
    taken = {k: 0 for k in queues}
    merged: list[dict[str, Any]] = []

    while len(merged) < remaining:
        # Pick bucket with smallest (taken[k] / totals[k]) progress ratio
        best_k = min(
            (k for k, q in queues.items() if q),
            key=lambda k: (taken[k] / totals[k], k),
        )
        merged.append(queues[best_k].pop())
        taken[best_k] += 1
    return merged


def build_8k_prompt_portfolio(
    *,
    total_prompts: int = 8000,
    seed: int = 42,
    cache_dir: Path | None = None,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    if total_prompts < 20:
        raise ValueError("total_prompts must be >= 20")

    # Exact 35 : 25 : 20 : 20 domain targets
    n_reas = int(round(total_prompts * 0.35))
    n_en_p = int(round(total_prompts * 0.25))
    n_code = int(round(total_prompts * 0.20))
    n_ko_p = total_prompts - (n_reas + n_en_p + n_code)

    # Sub-targets including EN/KO & code-switching splits
    n_reas_en = int(round(n_reas * 0.75))
    n_reas_ko = n_reas - n_reas_en

    n_code_en = int(round(n_code * 0.70))
    n_code_ko = n_code - n_code_en
    n_code_en_json = min(n_code_en // 3, 450)
    n_code_en_algo = n_code_en - n_code_en_json

    specs = [
        ("openthoughts", "open-thoughts/OpenThoughts-114k", "metadata", "train", ["problem", "domain"], 18000),
        ("magicoder", "ise-uiuc/Magicoder-OSS-Instruct-75K", "default", "train", ["problem"], 6000),
        ("hermes_json", "NousResearch/hermes-function-calling-v1", "json_mode_singleturn", "train", ["conversations"], 2000),
        ("hermes_func", "NousResearch/hermes-function-calling-v1", "func_calling_singleturn", "train", ["conversations"], 2000),
        ("magpie", "Magpie-Align/Magpie-Pro-300K-Filtered", "default", "train", ["conversations"], 8000),
        ("ultrachat", "HuggingFaceH4/ultrachat_200k", "default", "train_sft", ["prompt"], 8000),
        ("evol_ko", "FreedomIntelligence/evol-instruct-korean", "default", "train", ["conversations"], 35000),
        ("koalpaca", "beomi/KoAlpaca-v1.1a", "default", "train", ["instruction"], 12000),
    ]

    raw_pools: dict[str, list[dict[str, Any]]] = {}
    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
        fut_map = {
            pool.submit(
                fetch_hf_dataset_rows,
                ds,
                cfg,
                sp,
                columns=cols,
                max_shards=4,
                max_rows=max(m_rows, total_prompts * 2),
                cache_dir=cache_dir,
            ): tag
            for tag, ds, cfg, sp, cols, m_rows in specs
        }
        for fut in concurrent.futures.as_completed(fut_map):
            tag = fut_map[fut]
            raw_pools[tag] = fut.result()

    rng = random.Random(seed)
    for tag in sorted(raw_pools):
        rng.shuffle(raw_pools[tag])

    dedup = PromptDeduplicator()

    # Pre-partition Korean `evol-instruct-korean` into code, reasoning (preferring code-switching), and prose
    ko_code_cands: list[str] = []
    ko_reas_cs_cands: list[str] = []
    ko_reas_pure_cands: list[str] = []
    ko_prose_evol_cands: list[str] = []

    for row in raw_pools["evol_ko"]:
        _, txt = _extract_first_user_and_system(row)
        if not _is_clean_korean(txt, min_chars=35, max_chars=4000, min_hangul=10):
            continue
        cat = _classify_korean_evol_prompt(txt)
        has_cs = len(_LATIN_WORD_RE.findall(txt)) >= 1
        if cat == "code":
            ko_code_cands.append(txt)
        elif cat == "reasoning":
            if has_cs:
                ko_reas_cs_cands.append(txt)
            else:
                ko_reas_pure_cands.append(txt)
        else:
            ko_prose_evol_cands.append(txt)

    # 1) Build `reasoning_math_swe` (2,800: 75% EN OpenThoughts + 25% KO/Code-Switching)
    b_reas: list[dict[str, Any]] = []
    for row in raw_pools["openthoughts"]:
        if len(b_reas) >= n_reas_en:
            break
        _, txt = _extract_first_user_and_system(row)
        if not _is_clean_english(txt, min_chars=60, max_chars=5000):
            continue
        if dedup.try_register(txt):
            b_reas.append(
                _make_record(
                    domain="reasoning_math_swe",
                    lang="en",
                    source="open-thoughts/OpenThoughts-114k",
                    thinking_mode="high",
                    user_text=txt,
                )
            )

    # Prioritize Korean prompts with natural English/math symbol code-switching first
    for txt in ko_reas_cs_cands + ko_reas_pure_cands + ko_prose_evol_cands:
        if len(b_reas) >= n_reas:
            break
        if dedup.try_register(txt):
            has_cs = len(_LATIN_WORD_RE.findall(txt)) >= 1
            b_reas.append(
                _make_record(
                    domain="reasoning_math_swe",
                    lang="ko_en_cs" if has_cs else "ko",
                    source="FreedomIntelligence/evol-instruct-korean",
                    thinking_mode="high",
                    user_text=txt,
                )
            )
    _assign_thinking_modes(b_reas, high_ratio=0.85, rng=rng)

    # 2) Build `code_structured` (1,600: 70% EN Magicoder+Hermes JSON/Func + 30% KO->EN CoT/Code)
    b_code: list[dict[str, Any]] = []
    hermes_mixed = list(raw_pools["hermes_json"]) + list(raw_pools["hermes_func"])
    rng.shuffle(hermes_mixed)
    for row in hermes_mixed:
        if len(b_code) >= n_code_en_json:
            break
        sys_txt, txt = _extract_first_user_and_system(row)
        if not _is_clean_english(txt, min_chars=30, max_chars=4000):
            continue
        # Keep system schema bounded so prompt fits cleanly inside 4608 max_seq_len alongside 4096 output
        if sys_txt and len(sys_txt) > 2200:
            continue
        if dedup.try_register(txt, sys_txt):
            b_code.append(
                _make_record(
                    domain="code_structured",
                    lang="en",
                    source="NousResearch/hermes-function-calling-v1",
                    thinking_mode="no_think",
                    user_text=txt,
                    system_text=sys_txt,
                )
            )

    target_en_code_total = n_code_en
    for row in raw_pools["magicoder"]:
        if len(b_code) >= target_en_code_total:
            break
        _, txt = _extract_first_user_and_system(row)
        if not _is_clean_english(txt, min_chars=50, max_chars=4500):
            continue
        if dedup.try_register(txt):
            b_code.append(
                _make_record(
                    domain="code_structured",
                    lang="en",
                    source="ise-uiuc/Magicoder-OSS-Instruct-75K",
                    thinking_mode="no_think",
                    user_text=txt,
                )
            )

    for txt in ko_code_cands + ko_reas_cs_cands:
        if len(b_code) >= n_code:
            break
        if dedup.try_register(txt):
            b_code.append(
                _make_record(
                    domain="code_structured",
                    lang="ko_en_cs",
                    source="FreedomIntelligence/evol-instruct-korean",
                    thinking_mode="no_think",
                    user_text=txt,
                )
            )
    _assign_thinking_modes(b_code, high_ratio=0.45, rng=rng)

    # 3) Build `en_prose` (2,000: 50% Magpie-Pro + 50% UltraChat non-code prose)
    b_en_p: list[dict[str, Any]] = []
    n_magpie_target = n_en_p // 2
    for row in raw_pools["magpie"]:
        if len(b_en_p) >= n_magpie_target:
            break
        _, txt = _extract_first_user_and_system(row)
        if not _is_clean_english(txt, min_chars=55, max_chars=3500) or _looks_like_en_code(txt):
            continue
        if dedup.try_register(txt):
            b_en_p.append(
                _make_record(
                    domain="en_prose",
                    lang="en",
                    source="Magpie-Align/Magpie-Pro-300K-Filtered",
                    thinking_mode="high",
                    user_text=txt,
                )
            )

    for row in raw_pools["ultrachat"] + raw_pools["magpie"]:
        if len(b_en_p) >= n_en_p:
            break
        _, txt = _extract_first_user_and_system(row)
        if not _is_clean_english(txt, min_chars=55, max_chars=3500) or _looks_like_en_code(txt):
            continue
        if dedup.try_register(txt):
            b_en_p.append(
                _make_record(
                    domain="en_prose",
                    lang="en",
                    source="HuggingFaceH4/ultrachat_200k",
                    thinking_mode="high",
                    user_text=txt,
                )
            )
    _assign_thinking_modes(b_en_p, high_ratio=0.50, rng=rng)

    # 4) Build `ko_prose` (1,600: 50% evol-instruct-korean non-code prose + 50% KoAlpaca practical QA)
    b_ko_p: list[dict[str, Any]] = []
    n_ko_evol_target = n_ko_p // 2
    for txt in ko_prose_evol_cands:
        if len(b_ko_p) >= n_ko_evol_target:
            break
        if dedup.try_register(txt):
            b_ko_p.append(
                _make_record(
                    domain="ko_prose",
                    lang="ko",
                    source="FreedomIntelligence/evol-instruct-korean",
                    thinking_mode="high",
                    user_text=txt,
                )
            )

    for row in raw_pools["koalpaca"]:
        if len(b_ko_p) >= n_ko_p:
            break
        _, txt = _extract_first_user_and_system(row)
        if not _is_clean_korean(txt, min_chars=35, max_chars=2500, min_hangul=12):
            continue
        if _classify_korean_evol_prompt(txt) == "code":
            continue
        if dedup.try_register(txt):
            b_ko_p.append(
                _make_record(
                    domain="ko_prose",
                    lang="ko",
                    source="beomi/KoAlpaca-v1.1a",
                    thinking_mode="high",
                    user_text=txt,
                )
            )

    # Top up from remaining evol_ko prose if KoAlpaca filter left any gap
    for txt in ko_prose_evol_cands:
        if len(b_ko_p) >= n_ko_p:
            break
        if dedup.try_register(txt):
            b_ko_p.append(
                _make_record(
                    domain="ko_prose",
                    lang="ko",
                    source="FreedomIntelligence/evol-instruct-korean",
                    thinking_mode="high",
                    user_text=txt,
                )
            )
    _assign_thinking_modes(b_ko_p, high_ratio=0.50, rng=rng)

    buckets = {
        "reasoning_math_swe": b_reas,
        "en_prose": b_en_p,
        "code_structured": b_code,
        "ko_prose": b_ko_p,
    }
    interleaved = interleave_stratified_buckets(buckets, seed=seed)

    summary = {
        "total": len(interleaved),
        "unique_exact_hashes": len(dedup.seen_exact),
        "by_domain": dict(Counter(r["domain"] for r in interleaved)),
        "by_lang": dict(Counter(r["lang"] for r in interleaved)),
        "by_thinking_mode": dict(Counter(r["thinking_mode"] for r in interleaved)),
        "by_source": dict(Counter(r["source"] for r in interleaved)),
    }
    return interleaved, summary


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument(
        "--output",
        type=Path,
        required=True,
        help="Output JSONL path (ready for `rollout_dfly21_corpus.py --input-jsonl`)",
    )
    ap.add_argument("--total", type=int, default=8000, help="Total deduplicated prompts (default: 8000)")
    ap.add_argument(
        "--cache-dir",
        type=Path,
        default=Path(os.environ.get("CACHE_DIR", Path.home() / ".cache" / "spark-hy41-jit")) / "hf_prompt_shards",
        help="Local cache dir for downloaded HF Parquet shards",
    )
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args(argv)

    records, summary = build_8k_prompt_portfolio(
        total_prompts=args.total,
        seed=args.seed,
        cache_dir=args.cache_dir,
    )
    if len(records) != args.total:
        raise RuntimeError(f"Expected {args.total} prompts, built {len(records)}: {summary}")

    args.output.parent.mkdir(parents=True, exist_ok=True)
    tmp = args.output.with_suffix(args.output.suffix + ".tmp")
    with tmp.open("w", encoding="utf-8") as f:
        for rec in records:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    tmp.replace(args.output)

    print(
        f"[ok] Built {summary['total']:,} deduplicated prompts -> {args.output}\n"
        f"     domains  = {summary['by_domain']}\n"
        f"     langs    = {summary['by_lang']}\n"
        f"     thinking = {summary['by_thinking_mode']}\n"
        f"     sources  = {summary['by_source']}",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
