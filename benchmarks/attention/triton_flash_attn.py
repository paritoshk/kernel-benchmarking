"""
Triton Flash Attention kernel.

Custom implementation of Flash Attention using Triton for benchmarking.
Uses tiled computation and online softmax to avoid materializing NxN matrix.
"""

import torch
import triton
import triton.language as tl


@triton.jit
def flash_attn_kernel(
    Q,
    K,
    V,
    Out,
    stride_qb,
    stride_qh,
    stride_qm,
    stride_qk,
    stride_kb,
    stride_kh,
    stride_kn,
    stride_kk,
    stride_vb,
    stride_vh,
    stride_vn,
    stride_vk,
    stride_ob,
    stride_oh,
    stride_om,
    stride_ok,
    N_CTX,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
    scale: tl.constexpr,
):
    """
    Flash Attention forward kernel.

    Computes attention in tiles without materializing full NxN attention matrix.
    Uses online softmax for numerical stability.
    """
    # Program IDs
    pid_b = tl.program_id(0)  # batch
    pid_h = tl.program_id(1)  # head
    pid_m = tl.program_id(2)  # query block

    # Offsets
    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = tl.arange(0, BLOCK_N)
    offs_k = tl.arange(0, BLOCK_K)

    # Pointers to Q block [BLOCK_M, BLOCK_K]
    q_ptrs = (
        Q
        + pid_b * stride_qb
        + pid_h * stride_qh
        + offs_m[:, None] * stride_qm
        + offs_k[None, :] * stride_qk
    )
    # Load Q block
    q = tl.load(q_ptrs, mask=offs_m[:, None] < N_CTX, other=0.0)

    # Initialize accumulators for online softmax
    m_i = tl.zeros([BLOCK_M], dtype=tl.float32) - float("inf")  # max
    l_i = tl.zeros([BLOCK_M], dtype=tl.float32)  # sum of exp
    acc = tl.zeros([BLOCK_M, BLOCK_K], dtype=tl.float32)  # output accumulator

    # Iterate over K/V blocks
    for start_n in range(0, N_CTX, BLOCK_N):
        offs_n_curr = start_n + tl.arange(0, BLOCK_N)

        # Load K block [BLOCK_N, BLOCK_K]
        k_ptrs = (
            K
            + pid_b * stride_kb
            + pid_h * stride_kh
            + offs_n_curr[:, None] * stride_kn
            + offs_k[None, :] * stride_kk
        )
        k = tl.load(k_ptrs, mask=offs_n_curr[:, None] < N_CTX, other=0.0)

        # Compute QK^T [BLOCK_M, BLOCK_N]
        qk = tl.zeros([BLOCK_M, BLOCK_N], dtype=tl.float32)
        qk += tl.dot(q, tl.trans(k))
        qk *= scale

        # Mask out-of-bounds
        qk = tl.where(offs_n_curr[None, :] < N_CTX, qk, float("-inf"))

        # Online softmax update
        m_ij = tl.max(qk, axis=1)  # max per row
        m_new = tl.maximum(m_i, m_ij)
        alpha = tl.exp(m_i - m_new)
        beta = tl.exp(m_ij - m_new)
        l_new = alpha * l_i + beta * tl.sum(tl.exp(qk - m_ij[:, None]), axis=1)

        # Rescale accumulator
        acc = acc * alpha[:, None]

        # Load V block [BLOCK_N, BLOCK_K]
        v_ptrs = (
            V
            + pid_b * stride_vb
            + pid_h * stride_vh
            + offs_n_curr[:, None] * stride_vn
            + offs_k[None, :] * stride_vk
        )
        v = tl.load(v_ptrs, mask=offs_n_curr[:, None] < N_CTX, other=0.0)

        # Compute P @ V and accumulate
        p = tl.exp(qk - m_ij[:, None]) * beta[:, None]
        acc += tl.dot(p.to(v.dtype), v)

        # Update running stats
        m_i = m_new
        l_i = l_new

    # Final normalization
    acc = acc / l_i[:, None]

    # Store output
    out_ptrs = (
        Out
        + pid_b * stride_ob
        + pid_h * stride_oh
        + offs_m[:, None] * stride_om
        + offs_k[None, :] * stride_ok
    )
    tl.store(out_ptrs, acc.to(Out.dtype.element_ty), mask=offs_m[:, None] < N_CTX)


def triton_flash_attention(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    scale: float = None,
) -> torch.Tensor:
    """
    Triton Flash Attention.

    Args:
        q: Query tensor [batch, heads, seq_len, head_dim]
        k: Key tensor [batch, heads, seq_len, head_dim]
        v: Value tensor [batch, heads, seq_len, head_dim]
        scale: Attention scale (default: 1/sqrt(head_dim))

    Returns:
        Output tensor [batch, heads, seq_len, head_dim]
    """
    batch, heads, seq_len, head_dim = q.shape

    if scale is None:
        scale = head_dim**-0.5

    # Allocate output
    out = torch.empty_like(q)

    # Block sizes (tuned for H100)
    BLOCK_M = 64
    BLOCK_N = 64
    BLOCK_K = head_dim

    # Grid: (batch, heads, num_query_blocks)
    grid = (batch, heads, triton.cdiv(seq_len, BLOCK_M))

    flash_attn_kernel[grid](
        q,
        k,
        v,
        out,
        q.stride(0),
        q.stride(1),
        q.stride(2),
        q.stride(3),
        k.stride(0),
        k.stride(1),
        k.stride(2),
        k.stride(3),
        v.stride(0),
        v.stride(1),
        v.stride(2),
        v.stride(3),
        out.stride(0),
        out.stride(1),
        out.stride(2),
        out.stride(3),
        seq_len,
        BLOCK_M=BLOCK_M,
        BLOCK_N=BLOCK_N,
        BLOCK_K=BLOCK_K,
        scale=scale,
    )

    return out
