"""Core PhaseSAE PyTorch implementation."""

from collections.abc import Generator
from dataclasses import dataclass
from typing import Literal

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class PhaseSAEConfig:
    """Configuration for Phase-Multiplexed Sparse Autoencoder.

    Args:
        d_in (int): Input activation dimension (model hidden size).
        d_sae (int): Total dictionary latent dimension (must be divisible by num_phases).
        num_phases (int): Number of sequential phase micro-ticks P. Defaults to 4.
        k_per_phase (int): Active features selected per phase tick. Defaults to 4.
        apply_b_dec_to_input (bool): Whether to subtract b_dec before encoding. Defaults to True.
        exit_threshold (float | None): Normalized residual norm threshold for anytime early exit.
        device (str): PyTorch device. Defaults to "cpu".
        dtype (str): Tensor dtype. Defaults to "float32".
    """

    d_in: int
    d_sae: int
    num_phases: int = 4
    k_per_phase: int = 4
    apply_b_dec_to_input: bool = True
    exit_threshold: float | None = None
    device: str = "cpu"
    dtype: str = "float32"

    @property
    def d_sae_per_phase(self) -> int:
        return self.d_sae // self.num_phases

    @property
    def total_k(self) -> int:
        return self.k_per_phase * self.num_phases

    def __post_init__(self):
        if self.num_phases < 1:
            raise ValueError(f"num_phases must be >= 1, got {self.num_phases}")
        if self.d_sae % self.num_phases != 0:
            raise ValueError(
                f"d_sae ({self.d_sae}) must be divisible by num_phases ({self.num_phases})"
            )
        if self.k_per_phase > self.d_sae_per_phase:
            raise ValueError(
                f"k_per_phase ({self.k_per_phase}) cannot exceed d_sae_per_phase ({self.d_sae_per_phase})"
            )


class PhaseMultiplexedSAE(nn.Module):
    """Phase-Multiplexed Sparse Autoencoder (PhaseSAE).

    A time-division multiplexed dictionary learning architecture that tiles the tensor
    space across phase-clocked temporal micro-ticks. Operates on 1/P parameter slices
    against residual errors of prior phases, keeping peak streaming memory bandwidth
    bounded to 1/P while eliminating greedy feature competition.
    """

    def __init__(self, cfg: PhaseSAEConfig):
        super().__init__()
        self.cfg = cfg
        self.d_in = cfg.d_in
        self.d_sae = cfg.d_sae
        self.num_phases = cfg.num_phases
        self.k_per_phase = cfg.k_per_phase
        self.d_sae_per_phase = cfg.d_sae_per_phase
        self.total_k = cfg.total_k

        torch_dtype = getattr(torch, cfg.dtype)

        # Dictionary parameters
        self.W_enc = nn.Parameter(
            torch.empty(self.d_in, self.d_sae, dtype=torch_dtype)
        )
        self.b_enc = nn.Parameter(
            torch.zeros(self.d_sae, dtype=torch_dtype)
        )
        self.W_dec = nn.Parameter(
            torch.empty(self.d_sae, self.d_in, dtype=torch_dtype)
        )
        self.b_dec = nn.Parameter(
            torch.zeros(self.d_in, dtype=torch_dtype)
        )

        self.reset_parameters()
        self.to(device=cfg.device)

    def reset_parameters(self) -> None:
        """Initialize encoder and decoder weights."""
        nn.init.kaiming_uniform_(self.W_dec)
        with torch.no_grad():
            self.W_dec.data /= self.W_dec.data.norm(dim=-1, keepdim=True).clamp(min=1e-8)
            self.W_enc.data.copy_(self.W_dec.data.T)
            self.b_enc.data.zero_()
            self.b_dec.data.zero_()

    def process_input(self, x: torch.Tensor) -> torch.Tensor:
        if self.cfg.apply_b_dec_to_input:
            return x - self.b_dec
        return x

    def encode(
        self, x: torch.Tensor, exit_threshold: float | None = None
    ) -> torch.Tensor:
        """Sequential micro-tick residual contraction encoding."""
        sae_in = self.process_input(x)
        cur_residual = sae_in
        accumulated_recon = torch.zeros_like(sae_in)
        feature_acts = torch.zeros(
            *x.shape[:-1], self.d_sae, dtype=x.dtype, device=x.device
        )

        threshold = (
            exit_threshold if exit_threshold is not None else self.cfg.exit_threshold
        )
        m = self.d_sae_per_phase

        for p in range(self.num_phases):
            start_idx = p * m
            end_idx = (p + 1) * m

            w_enc_p = self.W_enc[:, start_idx:end_idx]
            b_enc_p = self.b_enc[start_idx:end_idx]
            w_dec_p = self.W_dec[start_idx:end_idx, :]

            # Project current residual onto phase tile
            pre_acts = cur_residual @ w_enc_p + b_enc_p
            post_relu = F.relu(pre_acts)

            # Top-K selection within phase tile
            topk_vals, topk_indices = torch.topk(
                post_relu, k=self.k_per_phase, dim=-1, sorted=False
            )
            acts_p = torch.zeros_like(post_relu).scatter_(-1, topk_indices, topk_vals)
            feature_acts[..., start_idx:end_idx] = acts_p

            # Partial decode & residual update
            recon_p = acts_p @ w_dec_p
            accumulated_recon = accumulated_recon + recon_p
            cur_residual = sae_in - accumulated_recon

            # Dynamic anytime early-exit check
            if threshold is not None:
                residual_ratio = cur_residual.norm(dim=-1) / (
                    sae_in.norm(dim=-1) + 1e-8
                )
                if (residual_ratio < threshold).all():
                    break

        return feature_acts

    def stream_phase_ticks(
        self, x: torch.Tensor, exit_threshold: float | None = None
    ) -> Generator[tuple[int, torch.Tensor, torch.Tensor, torch.Tensor], None, None]:
        """TDM generator yielding tick-by-tick results with bounded 1/P memory bandwidth."""
        sae_in = self.process_input(x)
        cur_residual = sae_in
        accumulated_recon = torch.zeros_like(sae_in)
        m = self.d_sae_per_phase
        threshold = (
            exit_threshold if exit_threshold is not None else self.cfg.exit_threshold
        )

        for p in range(self.num_phases):
            start_idx = p * m
            end_idx = (p + 1) * m

            w_enc_p = self.W_enc[:, start_idx:end_idx]
            b_enc_p = self.b_enc[start_idx:end_idx]
            w_dec_p = self.W_dec[start_idx:end_idx, :]

            pre_acts = cur_residual @ w_enc_p + b_enc_p
            post_relu = F.relu(pre_acts)
            topk_vals, topk_indices = torch.topk(
                post_relu, k=self.k_per_phase, dim=-1, sorted=False
            )
            acts_p = torch.zeros_like(post_relu).scatter_(-1, topk_indices, topk_vals)

            recon_p = acts_p @ w_dec_p
            accumulated_recon = accumulated_recon + recon_p
            cur_residual = sae_in - accumulated_recon

            yield (p, acts_p, recon_p, cur_residual)

            if threshold is not None:
                residual_ratio = cur_residual.norm(dim=-1) / (
                    sae_in.norm(dim=-1) + 1e-8
                )
                if (residual_ratio < threshold).all():
                    break

    def decode(self, feature_acts: torch.Tensor) -> torch.Tensor:
        """Decode latent activations back to activation space."""
        recon = feature_acts @ self.W_dec
        if self.cfg.apply_b_dec_to_input:
            recon = recon + self.b_dec
        return recon

    def forward(
        self, x: torch.Tensor, exit_threshold: float | None = None
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Forward pass returning (reconstruction, feature_acts)."""
        acts = self.encode(x, exit_threshold=exit_threshold)
        recon = self.decode(acts)
        return recon, acts
