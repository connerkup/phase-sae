"""Unit tests for Fused TDM PhaseSAE kernel."""

import pytest
import torch
from phase_sae.models import PhaseMultiplexedSAE, PhaseSAEConfig
from phase_sae.kernels.fused_tdm_phase_sae import fused_tdm_phase_sae


def test_fused_kernel_numerical_equivalence():
    torch.manual_seed(42)
    d_in = 64
    d_sae = 256
    num_phases = 4
    k_per_phase = 4

    cfg = PhaseSAEConfig(
        d_in=d_in,
        d_sae=d_sae,
        num_phases=num_phases,
        k_per_phase=k_per_phase,
        apply_b_dec_to_input=True,
    )
    sae = PhaseMultiplexedSAE(cfg)

    x = torch.randn(8, 16, d_in)

    # 1. Standard module execution
    ref_recon, ref_acts = sae(x)

    # 2. Fused kernel execution
    fused_recon, fused_acts, phases_run = fused_tdm_phase_sae(
        x,
        sae.W_enc,
        sae.b_enc,
        sae.W_dec,
        sae.b_dec,
        num_phases=num_phases,
        k_per_phase=k_per_phase,
        apply_b_dec=True,
    )

    # Verify numerical match
    torch.testing.assert_close(fused_recon, ref_recon, rtol=1e-5, atol=1e-5)
    torch.testing.assert_close(fused_acts, ref_acts, rtol=1e-5, atol=1e-5)
    assert (phases_run == 4).all()


def test_fused_kernel_dynamic_early_exit():
    torch.manual_seed(42)
    d_in = 32
    d_sae = 128
    num_phases = 4
    k_per_phase = 2

    cfg = PhaseSAEConfig(
        d_in=d_in,
        d_sae=d_sae,
        num_phases=num_phases,
        k_per_phase=k_per_phase,
        apply_b_dec_to_input=True,
    )
    sae = PhaseMultiplexedSAE(cfg)

    x = torch.randn(10, d_in)

    # Generous threshold (should exit early on some tokens)
    fused_recon, fused_acts, phases_run = fused_tdm_phase_sae(
        x,
        sae.W_enc,
        sae.b_enc,
        sae.W_dec,
        sae.b_dec,
        num_phases=num_phases,
        k_per_phase=k_per_phase,
        exit_threshold=0.85,
        apply_b_dec=True,
    )

    assert phases_run.shape == (10,)
    assert (phases_run >= 1).all()
    assert (phases_run <= 4).all()
    # At least one token should exit before phase 4 with threshold 0.85
    assert (phases_run < 4).any()
