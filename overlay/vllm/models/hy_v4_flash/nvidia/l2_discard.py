# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Explicit L2 cache-line discard for dead prefill scratch buffers on SM90+/SM12x.

During chunked prefill on DGX Spark GB10 (24 MiB shared L2 over 273 GB/s unified
LPDDR5X), large short-lived MoE/Engram scratch buffers remain dirty in L2 after
their sole consumer finishes. Issuing `discard.global.L2 [ptr], 128;` over the
strict interior 128-byte aligned sub-range `[a_begin, a_end)` (clamped to the
trailing 24 MiB GB10 L2 capacity) drops dirty L2 lines in-place with zero DRAM
writeback and 0-ULP numerical identity.

Environment:
  SPARK_HY41_PF_DISCARD_L2=1          enable (default: 1; set 0 to disable)
  SPARK_HY41_PF_DISCARD_MIN_BYTES     minimum tensor byte size to launch (default: 65536)
  SPARK_HY41_PF_DISCARD_MAX_BYTES     trailing byte window to discard (default: 25165824 = 24 MiB; 0 = unbounded)
"""

from __future__ import annotations

import os

import torch

from vllm.logger import init_logger
from vllm.platforms import current_platform
from vllm.triton_utils import tl, triton

logger = init_logger(__name__)

L2_CACHE_LINE_BYTES = 128
_BLOCK_LINES = 256
_MAX_GRID_CTAS = 96

_ENABLED = os.environ.get("SPARK_HY41_PF_DISCARD_L2", "1") != "0"
_MIN_DISCARD_BYTES = max(
    L2_CACHE_LINE_BYTES,
    int(os.environ.get("SPARK_HY41_PF_DISCARD_MIN_BYTES", "65536")),
)
_MAX_DISCARD_BYTES = max(
    0,
    int(os.environ.get("SPARK_HY41_PF_DISCARD_MAX_BYTES", str(24 * 1024 * 1024))),
)
_warmed_devices: set[int] = set()


def compute_discard_l2_aligned_range(
    addr: int, nbytes: int, max_bytes: int | None = None
) -> tuple[int, int]:
    if addr <= 0 or nbytes < L2_CACHE_LINE_BYTES:
        return 0, 0
    end = addr + nbytes
    cap = _MAX_DISCARD_BYTES if max_bytes is None else max_bytes
    start = max(addr, end - cap) if cap > 0 else addr
    mask = ~(L2_CACHE_LINE_BYTES - 1)
    a_begin = (start + (L2_CACHE_LINE_BYTES - 1)) & mask
    a_end = end & mask
    if a_end <= a_begin:
        return 0, 0
    return a_begin, (a_end - a_begin) >> 7


@triton.jit
def _discard_l2_128b_range_kernel(
    aligned_addr: tl.int64,
    num_lines: tl.int64,
    BLOCK: tl.constexpr,
):
    pid = tl.program_id(0).to(tl.int64)
    stride = tl.num_programs(0).to(tl.int64) * BLOCK
    base_offs = pid * BLOCK + tl.arange(0, BLOCK).to(tl.int64)
    for base_line in range(0, num_lines, stride):
        line = base_line + base_offs
        m = line < num_lines
        p_safe = tl.where(m, aligned_addr + (line << 7), aligned_addr)
        _ = tl.inline_asm_elementwise(
            "{\n\t"
            ".reg .pred %pm;\n\t"
            "setp.ne.u32 %pm, $2, 0;\n\t"
            "@%pm discard.global.L2 [$1], 128;\n\t"
            "mov.u32 $0, 0;\n\t"
            "}",
            "=r,l,r",
            [p_safe, m.to(tl.int32)],
            dtype=tl.int32,
            is_pure=False,
            pack=1,
        )


def _device_supports_l2_discard(device: torch.device) -> bool:
    if not _ENABLED or device.type != "cuda" or not current_platform.is_cuda():
        return False
    cap = current_platform.get_device_capability(device.index)
    return cap is not None and cap.major >= 9


def warmup_l2_discard(device: torch.device) -> bool:
    if not _device_supports_l2_discard(device):
        return False
    dev_idx = (
        device.index if device.index is not None else torch.cuda.current_device()
    )
    if dev_idx in _warmed_devices:
        return True
    _warmed_devices.add(dev_idx)
    scratch = torch.empty(
        (_MIN_DISCARD_BYTES + 2 * L2_CACHE_LINE_BYTES,),
        dtype=torch.uint8,
        device=device,
    )
    a_begin, total_lines = compute_discard_l2_aligned_range(
        scratch.data_ptr(), scratch.numel()
    )
    if total_lines >= 17:
        for n_lines in (1, 16, 17):
            grid = (min(_MAX_GRID_CTAS, triton.cdiv(n_lines, _BLOCK_LINES)),)
            _discard_l2_128b_range_kernel[grid](
                a_begin, n_lines, BLOCK=_BLOCK_LINES, num_warps=8
            )
        torch.cuda.synchronize(device)
    logger.info_once(
        "Hy4.1-flash prefill dead-buffer L2 discard ready (min_bytes=%d, max_bytes=%d, max_ctas=%d).",
        _MIN_DISCARD_BYTES,
        _MAX_DISCARD_BYTES,
        _MAX_GRID_CTAS,
    )
    return True


def discard_dead_l2(tensor: torch.Tensor | None) -> None:
    if not _ENABLED or tensor is None or not tensor.is_cuda:
        return
    if not tensor.is_contiguous():
        return
    nbytes = tensor.numel() * tensor.element_size()
    if nbytes < _MIN_DISCARD_BYTES:
        return
    if torch.cuda.is_current_stream_capturing():
        return
    if not _device_supports_l2_discard(tensor.device):
        return
    a_begin, num_lines = compute_discard_l2_aligned_range(tensor.data_ptr(), nbytes)
    if num_lines <= 0:
        return
    grid = (min(_MAX_GRID_CTAS, (num_lines + _BLOCK_LINES - 1) // _BLOCK_LINES),)
    _discard_l2_128b_range_kernel[grid](
        a_begin, num_lines, BLOCK=_BLOCK_LINES, num_warps=8
    )
