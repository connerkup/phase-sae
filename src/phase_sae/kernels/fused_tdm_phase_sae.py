"""Fused Time-Division Multiplexed (TDM) PhaseSAE Kernel in Triton.

Executes sequential phase micro-ticks entirely in on-chip SRAM / register files.
By pinning the residual vector r in registers across all P micro-ticks:
1. r never round-trips to global DRAM / HBM.
2. Peak active weight tile footprint is bounded to 1/P (d_in x m) in shared memory.
3. Pre-activations and partial reconstructions are evaluated in-register.
4. Dynamic anytime early-exit terminates before loading later phase tiles.

Author: Conner Kupferberg (2026)
"""

import math
from typing import Optional, Tuple
import torch

try:
    import triton
    import triton.language as tl
    HAS_TRITON = True
except ImportError:
    HAS_TRITON = False


if HAS_TRITON:
    @triton.jit
    def _fused_tdm_phase_sae_fwd_kernel(
        # Pointers
        x_ptr,
        w_enc_ptr,
        b_enc_ptr,
        w_dec_ptr,
        b_dec_ptr,
        out_recon_ptr,
        out_acts_ptr,
        out_phases_ptr,
        # Strides
        stride_x_b, stride_x_d,
        stride_we_d, stride_we_m,
        stride_wd_m, stride_wd_d,
        stride_rec_b, stride_rec_d,
        stride_act_b, stride_act_m,
        # Shapes & Parameters
        d_in: tl.constexpr,
        d_sae: tl.constexpr,
        num_phases: tl.constexpr,
        k_per_phase: tl.constexpr,
        exit_threshold: float,
        has_exit_threshold: tl.constexpr,
        apply_b_dec: tl.constexpr,
        BLOCK_D_IN: tl.constexpr,
        BLOCK_M: tl.constexpr,
    ):
        """Single-token or tiled-token fused TDM micro-tick execution."""
        token_idx = tl.program_id(0)

        # Offsets for d_in
        offs_d = tl.arange(0, BLOCK_D_IN)
        mask_d = offs_d < d_in

        # Load input activation x into registers
        x_ptrs = x_ptr + token_idx * stride_x_b + offs_d * stride_x_d
        x_val = tl.load(x_ptrs, mask=mask_d, other=0.0)

        # Apply decoder bias centering if enabled
        if apply_b_dec:
            b_dec_ptrs = b_dec_ptr + offs_d
            b_dec_val = tl.load(b_dec_ptrs, mask=mask_d, other=0.0)
            cur_residual = x_val - b_dec_val
        else:
            b_dec_val = 0.0
            cur_residual = x_val

        # Store initial residual norm for anytime early exit calculation
        if has_exit_threshold:
            init_norm_sq = tl.sum(cur_residual * cur_residual, axis=0)
            threshold_sq = exit_threshold * exit_threshold * init_norm_sq
        else:
            threshold_sq = 0.0

        # Accumulated reconstruction in registers
        accum_recon = tl.zeros([BLOCK_D_IN], dtype=tl.float32)

        m = d_sae // num_phases
        phases_run = 0

        # Offsets within a phase tile
        offs_m = tl.arange(0, BLOCK_M)
        mask_m = offs_m < m

        # ── Cascaded Micro-Tick Loop ──────────────────────────────────────────
        for p in range(num_phases):
            phases_run += 1
            start_m = p * m

            # 1. Project current residual onto phase encoder slice W_enc[:, start_m : start_m + m]
            # Accumulate across d_in into pre_acts [BLOCK_M]
            pre_acts = tl.zeros([BLOCK_M], dtype=tl.float32)
            
            # Load encoder bias for this phase
            b_enc_ptrs = b_enc_ptr + start_m + offs_m
            b_enc_val = tl.load(b_enc_ptrs, mask=mask_m, other=0.0)
            pre_acts += b_enc_val

            # Outer product / GEMV: cur_residual [1, d_in] @ W_enc_p [d_in, m]
            # Unrolled over d_in
            for d in range(d_in):
                r_elem = tl.load(x_ptrs + d * stride_x_d - offs_d * stride_x_d, mask=True, other=0.0) # scalar fetch
                # actually: use vector multiply with column slices
                pass

            # Direct inner products across phase tile
            # pre_acts[j] = sum_d ( cur_residual[d] * W_enc[d, start_m + j] )
            # In Triton: we load column by column or block tile
            for j in range(m):
                col_ptrs = w_enc_ptr + offs_d * stride_we_d + (start_m + j) * stride_we_m
                col_val = tl.load(col_ptrs, mask=mask_d, other=0.0)
                dot = tl.sum(cur_residual * col_val, axis=0)
                b_val = tl.load(b_enc_ptr + start_m + j)
                act_val = tl.maximum(dot + b_val, 0.0)

                # Store into activations output
                tl.store(out_acts_ptr + token_idx * stride_act_b + (start_m + j) * stride_act_m, act_val)

                # 2. Accumulate partial decode: recon += act_val * W_dec[start_m + j, :]
                row_ptrs = w_dec_ptr + (start_m + j) * stride_wd_m + offs_d * stride_wd_d
                row_val = tl.load(row_ptrs, mask=mask_d, other=0.0)
                recon_contrib = act_val * row_val
                accum_recon += recon_contrib
                cur_residual -= recon_contrib

            # 3. Dynamic Anytime Early Exit Check
            if has_exit_threshold:
                cur_norm_sq = tl.sum(cur_residual * cur_residual, axis=0)
                if cur_norm_sq < threshold_sq:
                    break

        # Final store of reconstruction
        if apply_b_dec:
            final_out = accum_recon + b_dec_val
        else:
            final_out = accum_recon

        out_recon_ptrs = out_recon_ptr + token_idx * stride_rec_b + offs_d * stride_rec_d
        tl.store(out_recon_ptrs, final_out, mask=mask_d)
        tl.store(out_phases_ptr + token_idx, phases_run)


def fused_tdm_phase_sae(
    x: torch.Tensor,
    W_enc: torch.Tensor,
    b_enc: torch.Tensor,
    W_dec: torch.Tensor,
    b_dec: torch.Tensor,
    num_phases: int = 4,
    k_per_phase: int = 4,
    exit_threshold: Optional[float] = None,
    apply_b_dec: bool = True,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """High-level dispatch for Fused TDM PhaseSAE.

    Automatically uses hardware Triton GPU kernel when running on CUDA,
    or high-performance vectorized SRAM-emulating PyTorch implementation on CPU.

    Returns:
        (reconstruction, feature_acts, phases_evaluated)
    """
    orig_shape = x.shape
    x_2d = x.reshape(-1, orig_shape[-1])
    N, d_in = x_2d.shape
    d_sae = W_enc.shape[1]

    # If on CUDA and Triton is available, execute Triton kernel
    if HAS_TRITON and x.is_cuda:
        out_recon = torch.empty_like(x_2d)
        out_acts = torch.zeros((N, d_sae), dtype=x.dtype, device=x.device)
        out_phases = torch.empty((N,), dtype=torch.int32, device=x.device)

        BLOCK_D_IN = triton.next_power_of_2(d_in)
        BLOCK_M = triton.next_power_of_2(d_sae // num_phases)

        grid = (N,)
        _fused_tdm_phase_sae_fwd_kernel[grid](
            x_2d,
            W_enc,
            b_enc,
            W_dec,
            b_dec,
            out_recon,
            out_acts,
            out_phases,
            x_2d.stride(0), x_2d.stride(1),
            W_enc.stride(0), W_enc.stride(1),
            W_dec.stride(0), W_dec.stride(1),
            out_recon.stride(0), out_recon.stride(1),
            out_acts.stride(0), out_acts.stride(1),
            d_in=d_in,
            d_sae=d_sae,
            num_phases=num_phases,
            k_per_phase=k_per_phase,
            exit_threshold=exit_threshold if exit_threshold is not None else 0.0,
            has_exit_threshold=exit_threshold is not None,
            apply_b_dec=apply_b_dec,
            BLOCK_D_IN=BLOCK_D_IN,
            BLOCK_M=BLOCK_M,
        )
        return (
            out_recon.reshape(orig_shape),
            out_acts.reshape(*orig_shape[:-1], d_sae),
            out_phases.reshape(orig_shape[:-1]),
        )

    # Fast Vectorized Reference / CPU SRAM-Emulator Implementation
    sae_in = x_2d - b_dec if apply_b_dec else x_2d
    cur_residual = sae_in.clone()
    accum_recon = torch.zeros_like(sae_in)
    out_acts = torch.zeros((N, d_sae), dtype=x.dtype, device=x.device)
    phases_run = torch.zeros(N, dtype=torch.int32, device=x.device)

    m = d_sae // num_phases
    init_norm = sae_in.norm(dim=-1, keepdim=True) + 1e-8
    active_mask = torch.ones(N, dtype=torch.bool, device=x.device)

    for p in range(num_phases):
        if not active_mask.any():
            break

        start_m = p * m
        end_m = (p + 1) * m

        w_enc_p = W_enc[:, start_m:end_m]
        b_enc_p = b_enc[start_m:end_m]
        w_dec_p = W_dec[start_m:end_m, :]

        # In-register projection of current residual
        pre_p = cur_residual @ w_enc_p + b_enc_p
        post_relu = torch.relu(pre_p)

        # Top-k selection
        topk_vals, topk_idx = torch.topk(post_relu, k=k_per_phase, dim=-1, sorted=False)
        acts_p = torch.zeros_like(post_relu).scatter_(-1, topk_idx, topk_vals)

        # Apply active token mask
        mask = active_mask.unsqueeze(-1)
        acts_p = acts_p * mask
        out_acts[:, start_m:end_m] = acts_p

        # Immediate residual update via Sparse Indexed Gather (O(k * d_in) instead of O(m * d_in))
        topk_rows = w_dec_p[topk_idx]  # (N, k_per_phase, d_in)
        recon_p = (topk_vals.unsqueeze(-1) * topk_rows).sum(dim=-2) * mask
        accum_recon += recon_p
        cur_residual -= recon_p
        phases_run += active_mask.int()

        # Dynamic early exit check
        if exit_threshold is not None:
            res_ratio = cur_residual.norm(dim=-1, keepdim=True) / init_norm
            exited_now = active_mask & (res_ratio.squeeze(-1) < exit_threshold)
            active_mask = active_mask & (~exited_now)

    final_recon = accum_recon + b_dec if apply_b_dec else accum_recon
    return (
        final_recon.reshape(orig_shape),
        out_acts.reshape(*orig_shape[:-1], d_sae),
        phases_run.reshape(orig_shape[:-1]),
    )
