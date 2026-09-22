"""Anytime inference wrapper and adaptive compute budgeting for PhaseSAE."""

from dataclasses import dataclass
from typing import Literal

import torch
from phase_sae.models import PhaseMultiplexedSAE


@dataclass
class AnytimeOutput:
    """Output from anytime PhaseSAE execution."""

    reconstruction: torch.Tensor
    feature_acts: torch.Tensor
    phases_executed: int
    final_residual_ratio: float
    early_exited: bool


class AnytimeSAE:
    """Wrapper that runs PhaseSAE under dynamic latency / energy / accuracy budgets."""

    def __init__(self, sae: PhaseMultiplexedSAE):
        self.sae = sae

    def run_under_budget(
        self,
        x: torch.Tensor,
        max_phases: int | None = None,
        exit_threshold: float | None = None,
    ) -> AnytimeOutput:
        """Run PhaseSAE up to max_phases or until residual falls below exit_threshold."""
        sae_in = self.sae.process_input(x)
        initial_norm = sae_in.norm(dim=-1).mean().item() + 1e-8

        cur_recon = torch.zeros_like(sae_in)
        accumulated_acts = torch.zeros(
            *x.shape[:-1], self.sae.d_sae, dtype=x.dtype, device=x.device
        )

        phases_run = 0
        early_exited = False
        final_ratio = 1.0
        m = self.sae.d_sae_per_phase

        limit = min(max_phases, self.sae.num_phases) if max_phases is not None else self.sae.num_phases

        for p, acts_p, recon_p, cur_residual in self.sae.stream_phase_ticks(x):
            if p >= limit:
                break

            phases_run += 1
            accumulated_acts[..., p * m : (p + 1) * m] = acts_p
            cur_recon = cur_recon + recon_p

            cur_norm = cur_residual.norm(dim=-1).mean().item()
            final_ratio = cur_norm / initial_norm

            if exit_threshold is not None and final_ratio < exit_threshold:
                early_exited = True
                break

        if self.sae.cfg.apply_b_dec_to_input:
            final_recon = cur_recon + self.sae.b_dec
        else:
            final_recon = cur_recon

        return AnytimeOutput(
            reconstruction=final_recon,
            feature_acts=accumulated_acts,
            phases_executed=phases_run,
            final_residual_ratio=final_ratio,
            early_exited=early_exited,
        )
