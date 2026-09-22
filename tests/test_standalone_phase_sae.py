"""Unit tests for standalone PhaseSAE reference implementation."""

import pytest
import torch
from phase_sae.models import PhaseMultiplexedSAE, PhaseSAEConfig
from phase_sae.anytime import AnytimeSAE


def test_phasesae_initialization():
    cfg = PhaseSAEConfig(d_in=64, d_sae=256, num_phases=4, k_per_phase=4)
    sae = PhaseMultiplexedSAE(cfg)

    assert sae.W_enc.shape == (64, 256)
    assert sae.W_dec.shape == (256, 64)
    assert sae.b_enc.shape == (256,)
    assert sae.b_dec.shape == (64,)
    assert sae.d_sae_per_phase == 64
    assert sae.total_k == 16


def test_phasesae_forward_and_reconstruction():
    torch.manual_seed(42)
    cfg = PhaseSAEConfig(d_in=32, d_sae=128, num_phases=4, k_per_phase=2)
    sae = PhaseMultiplexedSAE(cfg)

    x = torch.randn(8, 16, 32)
    recon, acts = sae(x)

    assert recon.shape == x.shape
    assert acts.shape == (8, 16, 128)

    # Check that sparsity per phase is strictly bounded
    m = cfg.d_sae_per_phase
    for p in range(4):
        phase_acts = acts[:, :, p * m : (p + 1) * m]
        active_per_token = (phase_acts > 0).float().sum(dim=-1)
        assert (active_per_token <= 2).all()


def test_phasesae_streaming_generator():
    cfg = PhaseSAEConfig(d_in=16, d_sae=64, num_phases=4, k_per_phase=2)
    sae = PhaseMultiplexedSAE(cfg)

    x = torch.randn(4, 16)
    ticks = list(sae.stream_phase_ticks(x))
    assert len(ticks) == 4

    residuals = []
    for p, acts_p, recon_p, cur_residual in ticks:
        assert acts_p.shape == (4, 16)
        assert recon_p.shape == (4, 16)
        assert cur_residual.shape == (4, 16)
        residuals.append(cur_residual.norm(dim=-1).mean().item())


def test_anytime_sae_budgeting():
    cfg = PhaseSAEConfig(d_in=32, d_sae=128, num_phases=4, k_per_phase=2)
    sae = PhaseMultiplexedSAE(cfg)
    anytime = AnytimeSAE(sae)

    x = torch.randn(4, 32)
    out_2 = anytime.run_under_budget(x, max_phases=2)
    assert out_2.phases_executed == 2
    assert not out_2.early_exited

    out_all = anytime.run_under_budget(x, max_phases=4)
    assert out_all.phases_executed == 4
