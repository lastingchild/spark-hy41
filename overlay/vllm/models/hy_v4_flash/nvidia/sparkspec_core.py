# SPDX-License-Identifier: LicenseRef-MITNC-1.0
# SPDX-FileCopyrightText: Copyright (c) 2026 Seoul Information Evaluation Co., Ltd.
"""Universal model-agnostic SparkSpec core primitives for vLLM on NVIDIA DGX Spark.

Decouples the model-independent SparkSpec speculative decoding engine from
model-specific attention/indexer constraints (such as Hy4.1-flash's `IndexPool`
`ratio=4`, `FlashEngram`, and `fp8_ds_mla` KV layout):

  1. `SparkSpecConfig`: Runtime configuration for multi-branch tree topologies,
     online `DCS` (Dynamic Confidence-Acceptance Shaping), phase-gated Step-1
     `1B/2B` drafting, and unified Plackett-Luce probabilistic multi-sibling
     sparse residual verification (`KL = 0.000000`).
  2. `SparkSpecStepStateSchema`: Model-agnostic 8-word (`int32[max_slots, 8]`)
     in-graph tree descriptor captured by fixed device pointer inside `<= 64`
     FULL decode CUDA graphs (`0` extra graph captures, `0` host syncs).
  3. `SparkSpecAttentionAdapter`: Pluggable constraint protocol supporting both
     unconstrained standard KV caches (`UnconstrainedStandardKVAdapter` for
     GQA/MHA/standard MLA models such as Qwen3, Llama, DeepSeek) and block-pooled
     indexers (`BlockPooledIndexAdapter(ratio=4)` for Hy4.1-flash).
  4. `SparkSpecDCSController`: Zero-CPU-sync per-request GPU `[alpha_ema, rescue_ema]`
     tracker and threshold modulator that protects long linear streaks on
     structured/code workloads while opening multi-sibling root branching on
     high-entropy prose decision points.
"""

from __future__ import annotations

import math
import os
from dataclasses import dataclass
from typing import Protocol, runtime_checkable

import torch

TOPO_LINEAR: int = 0
TOPO_ROOT_Y: int = 1
TOPO_ROOT_STAR3: int = 2
TOPO_BUSH_2X2: int = 3
TOPO_DEEP_Y: int = 4
TOPO_BUSH_BIN2_FULL: int = 5
TOPO_BUSH_ASYM_D2: int = 6
TOPO_FORK_D0_D1: int = 7

SPARKSPEC_DEFAULT_EMA_DECAY: float = 0.85
SPARKSPEC_DEFAULT_INIT_ALPHA: float = 0.65
SPARKSPEC_DEFAULT_T5_MAX_REQS: int = 2
SPARKSPEC_DEFAULT_T5_MAX_ALPHA: float = 0.55


def _env_flag(name: str, default: str = "1") -> bool:
    return os.environ.get(name, default).strip().lower() in (
        "1",
        "true",
        "yes",
        "on",
    )


def _env_float(name: str, default: float) -> float:
    raw = os.environ.get(name, "").strip()
    if not raw:
        return default
    try:
        return float(raw)
    except ValueError:
        return default


def _env_int(name: str, default: int) -> int:
    raw = os.environ.get(name, "").strip()
    if not raw:
        return default
    try:
        return int(raw)
    except ValueError:
        return default


def spark_hy41_sparkspec_dcs_enabled() -> bool:
    return _env_flag("SPARK_HY41_SPARKSPEC_DCS", "1")


def spark_hy41_sparkspec_phase_gate_enabled() -> bool:
    return _env_flag("SPARK_HY41_SPARKSPEC_PHASE_GATE", "1")


def spark_hy41_sparkspec_prob_tree_enabled() -> bool:
    return _env_flag("SPARK_HY41_SPARKSPEC_PROB_TREE", "1")


def spark_hy41_sparkspec_dcs_decay() -> float:
    return min(max(_env_float("SPARK_HY41_SPARKSPEC_DCS_DECAY", SPARKSPEC_DEFAULT_EMA_DECAY), 0.50), 0.98)


def spark_hy41_sparkspec_t5_enabled() -> bool:
    return _env_flag("SPARK_HY41_SPARKSPEC_T5", "0")


def spark_hy41_sparkspec_t5_max_reqs() -> int:
    return max(1, min(4, _env_int("SPARK_HY41_SPARKSPEC_T5_MAX_REQS", SPARKSPEC_DEFAULT_T5_MAX_REQS)))


def spark_hy41_sparkspec_t5_max_alpha() -> float:
    return min(max(_env_float("SPARK_HY41_SPARKSPEC_T5_MAX_ALPHA", SPARKSPEC_DEFAULT_T5_MAX_ALPHA), 0.0), 1.0)


@dataclass(frozen=True)
class SparkSpecConfig:
    """Model-agnostic runtime parameters for SparkSpec Phase 2 / Wave 17.3."""

    max_reqs: int = 4
    max_q: int = 8
    max_siblings: int = 4
    max_moves: int = 3
    state_slots: int = 64
    enable_tree: bool = True
    enable_multi_branch: bool = True
    enable_dcs: bool = True
    enable_phase_gate: bool = True
    enable_prob_tree: bool = True
    enable_t5: bool = False
    t5_max_reqs: int = SPARKSPEC_DEFAULT_T5_MAX_REQS
    t5_max_alpha: float = SPARKSPEC_DEFAULT_T5_MAX_ALPHA
    dcs_decay: float = SPARKSPEC_DEFAULT_EMA_DECAY
    dcs_init_alpha: float = SPARKSPEC_DEFAULT_INIT_ALPHA
    tau_split: float = 0.80
    min_alt_utility_t0: float = 0.09
    min_alt_utility_t1: float = 0.105
    temp_beta: float = 0.0
    av_boost_scale: float = 0.35

    @classmethod
    def from_env(cls, *, default_max_reqs: int = 4, default_max_q: int = 8) -> "SparkSpecConfig":
        raw_reqs = _env_int(
            "SPARK_HY41_YTREE_MAX_REQS",
            _env_int("SPARK_HY41_SPARKSPEC_MAX_REQS", default_max_reqs),
        )
        return cls(
            max_reqs=max(1, min(default_max_reqs, raw_reqs)),
            max_q=default_max_q,
            enable_tree=_env_flag("SPARK_HY41_YTREE", "1"),
            enable_multi_branch=_env_flag("SPARK_HY41_SPARKSPEC_BUSH", "1"),
            enable_dcs=spark_hy41_sparkspec_dcs_enabled(),
            enable_phase_gate=spark_hy41_sparkspec_phase_gate_enabled(),
            enable_prob_tree=spark_hy41_sparkspec_prob_tree_enabled(),
            enable_t5=spark_hy41_sparkspec_t5_enabled(),
            t5_max_reqs=spark_hy41_sparkspec_t5_max_reqs(),
            t5_max_alpha=spark_hy41_sparkspec_t5_max_alpha(),
            dcs_decay=spark_hy41_sparkspec_dcs_decay(),
            tau_split=_env_float("SPARK_HY41_YTREE_TAU_SPLIT", 0.80),
            min_alt_utility_t0=_env_float("SPARK_HY41_YTREE_MIN_ALT_UTILITY_T0", 0.09),
            min_alt_utility_t1=_env_float("SPARK_HY41_YTREE_MIN_ALT_UTILITY_T1", 0.105),
            temp_beta=_env_float("SPARK_HY41_YTREE_TEMP_BETA", 0.0),
            av_boost_scale=max(0.0, _env_float("SPARK_HY41_YTREE_AV_BOOST_SCALE", 0.35)),
        )


@runtime_checkable
class SparkSpecAttentionAdapter(Protocol):
    """Protocol abstracting model-specific KV/indexer position constraints."""

    @property
    def adapter_name(self) -> str: ...

    @property
    def pool_ratio(self) -> int: ...

    def can_branch_at_depth(self, prefix_len: int, branch_depth: int) -> bool:
        """Return True when placing an off-trunk node at `prefix_len + branch_depth`
        requires zero post-verify indexer re-pooling."""
        ...

    def can_depth2_conditioned_branch(self, prefix_len: int) -> bool:
        """Return True when both depth-1 (`a0`) and depth-2 (`a1`) off-trunk nodes
        can be evaluated without triggering block-pool finalization."""
        ...


class UnconstrainedStandardKVAdapter:
    """Default adapter for standard paged-KV models (Llama, Qwen, DeepSeek MLA without block-4 pooling)."""

    @property
    def adapter_name(self) -> str:
        return "standard_paged_kv"

    @property
    def pool_ratio(self) -> int:
        return 1

    def can_branch_at_depth(self, prefix_len: int, branch_depth: int) -> bool:
        return prefix_len >= 0 and branch_depth >= 1

    def can_depth2_conditioned_branch(self, prefix_len: int) -> bool:
        return prefix_len >= 0


class BlockPooledIndexAdapter:
    """Adapter for block-pooled sparse attention indexers (e.g. Hy4.1-flash `IndexPool` `ratio=4`)."""

    def __init__(self, ratio: int = 4) -> None:
        if ratio < 2 or (ratio & (ratio - 1)) != 0:
            raise ValueError(f"BlockPooledIndexAdapter expects power-of-2 ratio >= 2, got {ratio}")
        self._ratio = int(ratio)
        self._mask = self._ratio - 1
        self._shift = int(math.log2(self._ratio))

    @property
    def adapter_name(self) -> str:
        return f"block_pooled_r{self._ratio}"

    @property
    def pool_ratio(self) -> int:
        return self._ratio

    def can_branch_at_depth(self, prefix_len: int, branch_depth: int) -> bool:
        pos = int(prefix_len) + int(branch_depth)
        return (pos & self._mask) != self._mask

    def can_depth2_conditioned_branch(self, prefix_len: int) -> bool:
        pos_d1 = int(prefix_len) + 1
        pos_d2 = int(prefix_len) + 2
        return (
            ((pos_d1 & self._mask) != self._mask)
            and ((pos_d2 & self._mask) != self._mask)
            and ((pos_d2 >> self._shift) == (pos_d1 >> self._shift))
        )


class SparkSpecStepStateSchema:
    """Helper encoder/decoder for the universal `int32[max_slots, 8]` in-graph tree descriptor."""

    WORDS: int = 8

    @staticmethod
    def encode_row(
        *,
        best_topo: int,
        q_start: int,
        q_len: int,
        prefix_len: int,
        deep_d: int = 0,
    ) -> tuple[int, int, int, int, int, int, int, int]:
        if best_topo == TOPO_LINEAR or q_len <= 2 or q_len > 8:
            return (0, 0, 0, 0, 0, 0, 0, 0)
        if best_topo == TOPO_BUSH_BIN2_FULL:
            n_alt, min_q = 4, 7
        elif best_topo == TOPO_BUSH_ASYM_D2:
            n_alt, min_q = 3, 6
        elif best_topo == TOPO_FORK_D0_D1:
            n_alt, min_q = 2, 5
        elif best_topo in (TOPO_ROOT_STAR3, TOPO_BUSH_2X2):
            n_alt, min_q = 2, 4
        elif best_topo == TOPO_DEEP_Y:
            if deep_d < 1 or deep_d >= q_len - 2:
                return (0, 0, 0, 0, 0, 0, 0, 0)
            n_alt, min_q = 1, 4
        elif best_topo == TOPO_ROOT_Y:
            n_alt, min_q = 1, 3
        else:
            return (0, 0, 0, 0, 0, 0, 0, 0)
        if q_len < min_q:
            return (0, 0, 0, 0, 0, 0, 0, 0)
        trunk_len = q_len - n_alt
        u1 = trunk_len
        u2 = trunk_len + 1
        u3 = trunk_len + 2
        u4 = trunk_len + 3

        depth_pack = 0
        parent_pack = 0
        for u in range(8):
            if u < q_len:
                if u == u1 and n_alt >= 1:
                    d_u = (deep_d + 1) if best_topo == TOPO_DEEP_Y else 1
                    p_u = deep_d if best_topo == TOPO_DEEP_Y else 0
                elif u == u2 and n_alt >= 2:
                    d_u = 1 if best_topo == TOPO_ROOT_STAR3 else 2
                    p_u = 0 if best_topo == TOPO_ROOT_STAR3 else (1 if best_topo == TOPO_FORK_D0_D1 else u1)
                elif u == u3 and n_alt >= 3:
                    d_u = 2
                    p_u = 1
                elif u == u4 and n_alt >= 4:
                    d_u = 2
                    p_u = u1
                else:
                    d_u = u
                    p_u = 15 if u == 0 else (u - 1)
            else:
                d_u = 0
                p_u = 15
            depth_pack |= (d_u & 0xF) << (4 * u)
            parent_pack |= (p_u & 0xF) << (4 * u)

        id_chain = 0x76543210
        if best_topo == TOPO_DEEP_Y:
            sh = 4 * min(max(deep_d + 1, 1), 7)
            anc_u1 = (id_chain & ((1 << sh) - 1)) | ((u1 & 0xF) << sh)
        else:
            anc_u1 = (u1 & 0xF) << 4

        if best_topo == TOPO_ROOT_STAR3:
            anc_u2 = (u2 & 0xF) << 4
        elif best_topo == TOPO_FORK_D0_D1:
            anc_u2 = ((u2 & 0xF) << 8) | (1 << 4)
        elif best_topo in (TOPO_BUSH_2X2, TOPO_BUSH_ASYM_D2, TOPO_BUSH_BIN2_FULL):
            anc_u2 = ((u2 & 0xF) << 8) | ((u1 & 0xF) << 4)
        else:
            anc_u2 = 0

        def _to_i32(v: int) -> int:
            v &= 0xFFFFFFFF
            return v - 0x100000000 if (v & 0x80000000) else v

        return (
            int(n_alt),
            int(q_start),
            int(q_len),
            int(prefix_len),
            _to_i32(depth_pack),
            _to_i32(parent_pack),
            _to_i32(anc_u1),
            _to_i32(anc_u2),
        )

    @staticmethod
    def ancestor_at_depth(state_row: torch.Tensor | tuple[int, ...], local_u: int, rel_depth: int) -> int:
        ydrop = int(state_row[0])
        q_len = int(state_row[2])
        if ydrop <= 0 or local_u < q_len - ydrop:
            return int(rel_depth)
        if rel_depth <= 0:
            return 0
        dpack = int(state_row[4]) & 0xFFFFFFFF
        ppack = int(state_row[5]) & 0xFFFFFFFF
        cur_u = int(local_u) & 0xF
        cur_d = (dpack >> (4 * cur_u)) & 0xF
        if rel_depth > cur_d:
            return 0
        for _ in range(7):
            if cur_d == rel_depth:
                return int(cur_u)
            if cur_d <= 0 or cur_u >= 8:
                break
            cur_u = (ppack >> (4 * cur_u)) & 0xF
            cur_d -= 1
        return 0


@dataclass(frozen=True)
class SparkSpecDCSModulation:
    """Effective per-request tree-shaping thresholds computed by `SparkSpecDCSController`."""

    logit_tau_eff: float
    min_alt_u0_eff: float
    min_alt_u1_eff: float
    two_alt_hurdle: float
    tail_surv_scale: float
    av_boost_eff: float = 0.35


class SparkSpecDCSController:
    """Zero-CPU-sync per-request rolling acceptance & branch-rescue EMA controller.

    `ema_state[slot, 0]` = `alpha_ema` in `[0, 1]` (rolling accepted-draft ratio)
    `ema_state[slot, 1]` = `rescue_ema` in `[0, 1]` (rolling off-trunk branch win rate)
    """

    def __init__(
        self,
        max_num_reqs: int,
        device: torch.device,
        *,
        init_alpha: float = SPARKSPEC_DEFAULT_INIT_ALPHA,
        decay: float = SPARKSPEC_DEFAULT_EMA_DECAY,
    ) -> None:
        self.max_num_reqs = int(max_num_reqs)
        self.device = device
        self.init_alpha = float(init_alpha)
        self.decay = float(decay)
        self.ema_state = torch.zeros(
            (self.max_num_reqs, 2), dtype=torch.float32, device=device
        )
        self.ema_state[:, 0].fill_(self.init_alpha)
        self._init_row = torch.tensor(
            [[self.init_alpha, 0.0]], dtype=torch.float32, device=device
        )

    def reset_slot_staging(self) -> tuple[float, float]:
        return (self.init_alpha, 0.0)

    def reset_slots(self, slot_indices: torch.Tensor) -> None:
        if slot_indices.numel() <= 0:
            return
        init_rows = self._init_row.expand(int(slot_indices.numel()), 2)
        self.ema_state.index_copy_(0, slot_indices.long(), init_rows)

    @staticmethod
    def modulate_thresholds(
        alpha_ema: float,
        rescue_ema: float,
        *,
        tau_split: float = 0.80,
        min_alt_u0: float = 0.09,
        min_alt_u1: float = 0.105,
        av_boost_scale: float = 0.35,
        enable_dcs: bool = True,
    ) -> SparkSpecDCSModulation:
        tau_clamped = min(max(tau_split, 1e-4), 1.0 - 1e-4)
        base_logit_tau = math.log(tau_clamped / (1.0 - tau_clamped))
        if not enable_dcs:
            return SparkSpecDCSModulation(
                logit_tau_eff=base_logit_tau,
                min_alt_u0_eff=min_alt_u0,
                min_alt_u1_eff=min_alt_u1,
                two_alt_hurdle=1.0e-4,
                tail_surv_scale=1.0,
                av_boost_eff=av_boost_scale,
            )

        a_clamped = min(max(alpha_ema, 0.0), 1.0)
        r_clamped = min(max(rescue_ema, 0.0), 1.0)
        dcs_high = min(max((a_clamped - 0.72) / 0.28, 0.0), 1.0)
        dcs_low = min(max((0.55 - a_clamped) / 0.35, 0.0), 1.0)

        # Shift logit_tau down up to -1.10 nats on high-acceptance chains (tau 0.85 -> ~0.65)
        # and up to +0.55 nats on high-entropy prose chains (tau 0.85 -> ~0.91).
        logit_tau_eff = base_logit_tau - 1.10 * dcs_high + 0.55 * dcs_low

        # Tighten alt-utility gate on linear streaks; relax gently on prose / proven branch rescues.
        util_scale = (1.0 + 0.55 * dcs_high) * max(0.65, 1.0 - 0.28 * dcs_low - 0.10 * r_clamped)
        min_u0_eff = min_alt_u0 * util_scale
        min_u1_eff = min_alt_u1 * util_scale

        # Extra hurdle against ydrop=2 tail truncation when linear chains are accepting >=72% of drafts.
        two_alt_hurdle = 1.0e-4 + 0.14 * dcs_high

        # Discount uncalibrated deep-tail steps (s4..s6) on low-acceptance high-entropy prose.
        tail_surv_scale = 1.0 - 0.18 * dcs_low

        # Couple g0-anchored AV boost (default 0.35 from Wave 17 12-Cell DecodeBench) to live
        # branch rescue_ema so flat unrescuing prose and high-acceptance streaks avoid q_len bloat.
        av_boost_eff = av_boost_scale * min(
            max(1.0 + 1.50 * r_clamped - 0.65 * dcs_high - 0.45 * dcs_low, 0.0),
            1.30,
        )

        return SparkSpecDCSModulation(
            logit_tau_eff=logit_tau_eff,
            min_alt_u0_eff=min_u0_eff,
            min_alt_u1_eff=min_u1_eff,
            two_alt_hurdle=two_alt_hurdle,
            tail_surv_scale=tail_surv_scale,
            av_boost_eff=av_boost_eff,
        )
