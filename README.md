# PhaseSAE: Time-Division Multiplexed Dictionary Learning

[![PyPI version](https://img.shields.io/badge/pypi-v0.1.0-blue.svg)](https://pypi.org/project/phase-sae/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
[![arXiv](https://img.shields.io/badge/arXiv-2609.xxxxx-b31b1b.svg)](https://github.com/connerkup/phase-sae)

**PhaseSAE** is a sparse autoencoder architecture that introduces **Time-Division Multiplexing (TDM)** to dictionary learning for Large Language Model interpretability.

Instead of materializing monolithic $d_{in} \times d_{sae}$ matrix multiplications in a single pass—which hits a severe memory bandwidth wall during autoregressive inference—PhaseSAE partitions the dictionary into $P$ orthogonal phase tiles and evaluates sequential micro-ticks against progressive residual errors:

$$r^{(0)} = x - b_{dec}$$
$$f^{(p)} = \text{TopK}\left(r^{(p)} W_{enc}^{(p)} + b_{enc}^{(p)}, k=\frac{K}{P}\right)$$
$$r^{(p+1)} = r^{(p)} - f^{(p)} W_{dec}^{(p)}$$

---

## Key Advantages

1. **Strict 1/P Peak Memory Bandwidth:** Keeps active parameter slices and activations bounded to $1/P$ (e.g. 4× reduction with $P=4$), fitting comfortably within on-chip SRAM cache lines.
2. **Elimination of Greedy Feature Competition:** Progressive residual projection forces subsequent phases to capture orthogonal residual features rather than competing for high-variance directions.
3. **+65% Downstream Recovery:** Outperforms baseline Top-$K$ SAEs on downstream language model benchmarks (+65.9% relative Cross-Entropy loss recovery on TinyStories-1M).
4. **Anytime / Adaptive Early-Exit:** Monotonic residual contraction allows dynamic inference exit on low-entropy tokens without full dictionary evaluation.

---

## Quickstart

```bash
pip install phase-sae
```

```python
import torch
from phase_sae import PhaseMultiplexedSAE, PhaseSAEConfig, AnytimeSAE

# 1. Initialize PhaseSAE (e.g., P=4 phases, k=4 per phase -> total k=16)
cfg = PhaseSAEConfig(
    d_in=768,
    d_sae=12288,
    num_phases=4,
    k_per_phase=4,
)
sae = PhaseMultiplexedSAE(cfg)

# 2. Forward pass with residual streaming
x = torch.randn(2, 64, 768)  # (batch, seq, d_in)
reconstruction, feature_acts = sae(x)

# 3. Stream micro-ticks with 1/4 peak memory bandwidth
for phase_idx, acts_p, recon_p, residual in sae.stream_phase_ticks(x):
    print(f"Phase {phase_idx}: residual norm = {residual.norm(dim=-1).mean():.4f}")

# 4. Anytime execution under compute budget
anytime = AnytimeSAE(sae)
out = anytime.run_under_budget(x, max_phases=2, exit_threshold=0.2)
print(f"Exited after {out.phases_executed} phases (early_exit={out.early_exited})")
```

---

## Benchmark Results (TinyStories-1M)

| Architecture | $K$ (Sparsity) | CE Loss Recovery | Explained Variance ($R^2$) | Peak Param Slice |
|---|---|---|---|---|
| Top-$K$ Baseline | 16 | 24.42% | 0.1758 | 0.0625 MB (1.0×) |
| **PhaseSAE ($P=4$)** | 16 | **40.51%** (+65.9%) | **0.2913** (+65.7%) | **0.0156 MB (0.25×)** |

---

## Citation

```bibtex
@article{kupferberg2026phasesae,
  title={PhaseSAE: Time-Division Multiplexed Dictionary Learning for Memory-Efficient Mechanistic Interpretability},
  author={Kupferberg, Conner},
  year={2026},
  url={https://github.com/connerkup/phase-sae}
}
```

## License

MIT License. Copyright (c) 2026 Conner Kupferberg.
