"""
Detection transformer models.

ComparisonDetectionTransformer
    Causal transformer with a comparison head: compares mean of last split_k
    hidden states ("recent") vs earlier ("historical") via a 2-layer MLP on
    [recent, hist, recent-hist, recent*hist].  Outputs one score per window.

SequenceDetectionTransformer
    Causal transformer with a plain per-step detection head: applies a 2-layer
    MLP to every hidden state h_t, producing a score at each time step.
    Designed for sequence-level BCE supervision (soft decaying labels).
"""
from __future__ import annotations

from typing import Tuple

import torch
import torch.nn as nn

from models.transformer_forecaster import CausalTransformerForecaster, TransformerConfig


class ComparisonDetectionTransformer(CausalTransformerForecaster):
    """
    Extends CausalTransformerForecaster with a comparison-based detection head.

    Parameters
    ----------
    cfg : TransformerConfig
    split_k : int
        Number of trailing context positions treated as "recent" (default 8).
        Remaining L-split_k positions are "historical".
        A switch that occurred <=split_k steps ago will appear in the recent
        window, making recent and historical encode different regimes.
    """

    def __init__(self, cfg: TransformerConfig, split_k: int = 8):
        super().__init__(cfg)
        self.split_k = split_k
        d = cfg.d_model
        self.detection_head = nn.Sequential(
            nn.Linear(4 * d, d),
            nn.GELU(),
            nn.Linear(d, 1),
        )

    def forward_detection(
        self,
        x: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Forward pass returning both next-step predictions and detection score.

        Parameters
        ----------
        x : (B, L, 1) input context

        Returns
        -------
        pred  : (B, L, 1) next-step predictions (same as base forward)
        score : (B, 1)    raw detection logit (sigmoid gives P(switch recently))
        """
        pred, h = super().forward(x, return_hidden=True)   # h: (B, L, d_model)

        B, L, d = h.shape
        k = min(self.split_k, L - 1)   # guard against very short contexts

        recent = h[:, -k:, :].mean(dim=1)          # (B, d)
        hist   = h[:, :-k, :].mean(dim=1)          # (B, d)

        feat  = torch.cat([recent, hist, recent - hist, recent * hist], dim=-1)  # (B, 4d)
        score = self.detection_head(feat)            # (B, 1)

        return pred, score

    def detection_score(self, x: torch.Tensor) -> torch.Tensor:
        """
        Convenience method: returns sigmoid(score) — P(switch recently) in [0,1].
        Input: (B, L, 1). Output: (B, 1).
        """
        _, score = self.forward_detection(x)
        return torch.sigmoid(score)


class SequenceDetectionTransformer(CausalTransformerForecaster):
    """
    Causal transformer with a per-step detection head.

    Unlike ComparisonDetectionTransformer (which outputs one score per window),
    this model outputs a detection score at every time step by applying a plain
    2-layer MLP to each hidden state h_t independently.

    Because the backbone is causal, h_t depends only on y_1,...,y_t, so each
    score s_t is a valid online estimate — no lookahead.

    Training: supervised with soft decaying labels d_t = exp(-alpha*(t-tau))
    for t > tau, via BCEWithLogitsLoss(pos_weight=...) summed over all steps.

    Parameters
    ----------
    cfg : TransformerConfig
        context_len should match the training series length (e.g. 512 or 64).
    """

    def __init__(self, cfg: TransformerConfig):
        super().__init__(cfg)
        d = cfg.d_model
        self.detection_head = nn.Sequential(
            nn.Linear(d, d // 2),
            nn.GELU(),
            nn.Linear(d // 2, 1),
        )

    def forward_detection(self, x: torch.Tensor) -> torch.Tensor:
        """
        Parameters
        ----------
        x : (B, L, 1)

        Returns
        -------
        score : (B, L, 1) raw logits, one per time step.
                Apply sigmoid for detection probabilities.
        """
        _, h = super().forward(x, return_hidden=True)   # h: (B, L, d_model)
        score = self.detection_head(h)                   # (B, L, 1)
        return score

    def detection_score(self, x: torch.Tensor) -> torch.Tensor:
        """Returns sigmoid scores (B, L, 1)."""
        return torch.sigmoid(self.forward_detection(x))
