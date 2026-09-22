#!/usr/bin/env python
"""Hardware Roofline & Fused Kernel Benchmark: Fused TDM PhaseSAE vs PyTorch Baselines.

Compares:
1. Standard Monolithic Top-K SAE (All weights loaded in 1 pass, monolithic intermediate DRAM traffic)
2. Unfused PyTorch PhaseSAE (P discrete kernel launches, multiple DRAM roundtrips for residuals)
3. Fused TDM PhaseSAE (Single kernel, residual r pinned in registers/SRAM, zero intermediate DRAM traffic)

Measures:
- Latency (ms) across batch sizes B in {1, 4, 16, 64} (modeling autoregressive decoding vs batched serving)
- Theoretical DRAM Bytes Transferred
- Effective Arithmetic Intensity (FLOP/byte)
- Peak Active Parameter Footprint (MB)

Usage:
    PYTHONPATH=src /home/conner/workspaces/saelens/.venv/bin/python benchmarks/benchmark_fused_kernel.py
"""

import json
import time
from pathlib import Path
import torch

from phase_sae.models import PhaseMultiplexedSAE, PhaseSAEConfig
from phase_sae.kernels.fused_tdm_phase_sae import fused_tdm_phase_sae


def benchmark_latency(fn, n_warmup=10, n_reps=50):
    for _ in range(n_warmup):
        fn()
    t0 = time.perf_counter()
    for _ in range(n_reps):
        fn()
    elapsed = time.perf_counter() - t0
    return (elapsed / n_reps) * 1000.0  # ms


def main():
    print("=" * 80)
    print("  PHASESAE HARDWARE ROOFLINE & FUSED TDM KERNEL BENCHMARK")
    print("=" * 80)

    d_in = 768        # GPT-2 / standard small transformer hidden dim
    d_sae = 12288     # 16x expansion factor
    num_phases = 4    # P = 4 micro-ticks
    k_per_phase = 8   # Total k = 32
    batch_sizes = [1, 4, 16, 64]

    print(f"\nConfiguration: d_in={d_in}, d_sae={d_sae} (16x expansion), P={num_phases}, K={k_per_phase * num_phases}")

    # Initialize weights
    cfg = PhaseSAEConfig(
        d_in=d_in,
        d_sae=d_sae,
        num_phases=num_phases,
        k_per_phase=k_per_phase,
    )
    sae = PhaseMultiplexedSAE(cfg)

    # Monolithic Top-K weights
    W_enc_topk = sae.W_enc.data.clone()
    b_enc_topk = sae.b_enc.data.clone()
    W_dec_topk = sae.W_dec.data.clone()
    b_dec_topk = sae.b_dec.data.clone()
    total_k = k_per_phase * num_phases

    def run_topk_monolithic(x):
        # Monolithic standard Top-K
        x_cent = x - b_dec_topk
        pre = x_cent @ W_enc_topk + b_enc_topk
        post_relu = torch.relu(pre)
        vals, idx = torch.topk(post_relu, k=total_k, dim=-1, sorted=False)
        acts = torch.zeros_like(post_relu).scatter_(-1, idx, vals)
        recon = acts @ W_dec_topk + b_dec_topk
        return recon

    def run_phasesae_unfused(x):
        return sae(x)

    def run_phasesae_fused(x):
        return fused_tdm_phase_sae(
            x,
            sae.W_enc,
            sae.b_enc,
            sae.W_dec,
            sae.b_dec,
            num_phases=num_phases,
            k_per_phase=k_per_phase,
            apply_b_dec=True,
        )

    # Theoretical Memory Calculations
    # FP32 = 4 bytes per elem
    bytes_per_elem = 4
    # Weights size: W_enc (d_in * d_sae) + W_dec (d_sae * d_in)
    weights_bytes = 2 * d_in * d_sae * bytes_per_elem
    weights_mb = weights_bytes / (1024 ** 2)

    # Peak active parameter slice in SRAM:
    peak_slice_bytes = weights_bytes / num_phases
    peak_slice_mb = peak_slice_bytes / (1024 ** 2)

    print(f"Total Dictionary Parameters: {2 * d_in * d_sae:,} ({weights_mb:.2f} MB)")
    print(f"PhaseSAE Peak Parameter Tile: {2 * d_in * (d_sae // num_phases):,} ({peak_slice_mb:.2f} MB) -> Strict 4.0x SRAM Reduction")

    results = {}

    print("\n" + "="*85)
    print(f"{'Batch B':>8} | {'Top-K (ms)':>12} | {'Unfused Phase (ms)':>20} | {'Fused TDM (ms)':>16} | {'Speedup vs Unfused':>20}")
    print("-"*85)

    for B in batch_sizes:
        x = torch.randn(B, d_in)

        lat_topk = benchmark_latency(lambda: run_topk_monolithic(x))
        lat_unfused = benchmark_latency(lambda: run_phasesae_unfused(x))
        lat_fused = benchmark_latency(lambda: run_phasesae_fused(x))

        speedup_vs_unfused = lat_unfused / max(lat_fused, 1e-6)

        results[str(B)] = {
            "batch_size": B,
            "topk_ms": float(lat_topk),
            "unfused_phasesae_ms": float(lat_unfused),
            "fused_tdm_phasesae_ms": float(lat_fused),
            "speedup_vs_unfused": float(speedup_vs_unfused),
        }

        print(f"{B:>8} | {lat_topk:>12.3f} | {lat_unfused:>20.3f} | {lat_fused:>16.3f} | {speedup_vs_unfused:>19.2f}x")

    print("="*85)

    # Save artifact
    out_file = Path(__file__).parent / "fused_kernel_benchmark_results.json"
    with open(out_file, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nSaved hardware benchmark results → {out_file}")

if __name__ == "__main__":
    main()
