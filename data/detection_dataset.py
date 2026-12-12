"""
SwitchDetectionDataset — sliding-window dataset with soft decayed detection targets.

For each timestep t the target is:
    detection_target[t] = exp(-alpha * (t - s))
where s is the most recent switch at or before t, and alpha=0.5.
If no switch has occurred yet in the series, target=0.

Returns (x, y, detection_target) where:
    x : (context_len, 1) float32 — context window
    y : (1,)             float32 — next value
    detection_target : ()        float32 scalar in [0, 1]
"""
from __future__ import annotations

import math
import numpy as np
import torch
from torch.utils.data import Dataset
from typing import Optional

from data.synthetic_npz_dataset import SlidingWindowDataset


class SwitchDetectionDataset(Dataset):
    """
    Wraps a standardised series and its state labels to produce
    soft-decayed detection targets for training a detection model.

    Parameters
    ----------
    y_std : (N,) float32 — standardised series
    states : (N,) int — ground-truth regime labels (0 or 1)
    context_len : int
    start_t : int — first target timestep (must be >= context_len)
    end_t : int — one past the last target timestep
    alpha : float — decay rate for the soft target (default 0.5)
    """

    def __init__(
        self,
        y_std: np.ndarray,
        states: np.ndarray,
        context_len: int,
        start_t: int,
        end_t: int,
        alpha: float = 0.5,
    ):
        self.L = context_len
        self.alpha = alpha
        self.y = y_std.astype(np.float32)
        self.states = states

        self.start_t = max(start_t, self.L)
        self.end_t = min(end_t, len(self.y))

        # Precompute soft targets for every timestep in [0, len(y))
        self._targets = self._compute_targets()

    def _compute_targets(self) -> np.ndarray:
        T = len(self.y)
        targets = np.zeros(T, dtype=np.float32)
        last_switch = -1
        for t in range(1, T):
            if self.states[t] != self.states[t - 1]:
                last_switch = t
            if last_switch >= 0:
                targets[t] = float(np.exp(-self.alpha * (t - last_switch)))
        return targets

    def __len__(self) -> int:
        return max(0, self.end_t - self.start_t)

    def __getitem__(self, i: int):
        t = self.start_t + int(i)
        ctx = self.y[t - self.L : t]
        tgt = self.y[t]
        x = torch.from_numpy(ctx).unsqueeze(-1)          # (L, 1)
        y = torch.tensor([tgt], dtype=torch.float32)     # (1,)
        det = torch.tensor(self._targets[t], dtype=torch.float32)  # scalar
        return x, y, det


class PoolDetectionDataset(Dataset):
    """
    Dataset built from a single-switch AR pool NPZ (produced by generate_switch_pool.py).

    Pool NPZ keys:
        series       : (N, T) float32 — per-row standardised series
        switch_times : (N,)   int32   — switch time index in [0, T)

    Each item is a window of length context_len ending at timestep t, with:
        x   : (context_len, 1) float32 — context window
        y   : (1,) float32            — next-step target
        det : () float32              — soft detection label:
                                         exp(-alpha * (t - tau)) if t > tau else 0.0

    Parameters
    ----------
    pool_path    : path to the pool NPZ file
    context_len  : window length (must be < T)
    alpha        : soft-label decay rate (default 0.15 — wider alarm window than
                   the per-dataset default of 0.5, since the pool series are longer)
    """

    def __init__(
        self,
        pool_path: str,
        context_len: int,
        alpha: float = 0.15,
        label_mode: str = "soft",
        binary_window: int = 15,
    ):
        data = np.load(pool_path)
        self._series = data["series"]                            # (N, T) float32
        self._tau    = data["switch_times"].astype(np.int64)    # (N,)
        self.L = context_len
        self.alpha = alpha
        self.label_mode = label_mode
        self.binary_window = binary_window

        self.N, self.T = self._series.shape
        self._wpb = self.T - self.L  # windows per series (target t in [L, T))
        if self._wpb <= 0:
            raise ValueError(f"series_len={self.T} is too short for context_len={self.L}")

    def __len__(self) -> int:
        return self.N * self._wpb

    def __getitem__(self, i: int):
        s   = i // self._wpb                     # series index
        t   = self.L + (i % self._wpb)           # target timestep in [L, T)
        tau = int(self._tau[s])

        ctx = self._series[s, t - self.L : t]   # (L,) float32
        tgt = float(self._series[s, t])

        dt = t - tau
        if self.label_mode == "binary":
            det = 1.0 if 0 < dt <= self.binary_window else 0.0
        else:
            det = 0.0 if dt <= 0 else math.exp(-self.alpha * dt)

        x = torch.from_numpy(ctx.copy()).unsqueeze(-1)       # (L, 1)
        y = torch.tensor([tgt], dtype=torch.float32)          # (1,)
        d = torch.tensor(det, dtype=torch.float32)            # scalar
        return x, y, d


class SequencePoolDataset(Dataset):
    """
    Dataset for sequence-level detection training (per-step BCE supervision).

    Each item is either:
      - The full series (if context_len == series_len): one item per series,
        returns (T, 1) input and (T,) per-step labels.
      - A sliding window (if context_len < series_len): many items per series,
        returns (context_len, 1) input and (context_len,) per-step labels.

    Labels at step t: d_t = exp(-alpha * (t - tau)) if t > tau else 0.
    For windowed mode, t is the absolute position within the series.

    Parameters
    ----------
    pool_path    : path to pool NPZ (keys: series (N,T), switch_times (N,))
    context_len  : length of each training sequence (<=T).
                   Use T (series length) for full-sequence mode.
    alpha        : soft-label decay rate (default 0.3)
    """

    def __init__(self, pool_path: str, context_len: int, alpha: float = 0.3):
        data = np.load(pool_path)
        self._series = data["series"]                         # (N, T) float32
        self._tau    = data["switch_times"].astype(np.int64) # (N,)
        self.N, self.T = self._series.shape
        self.L     = context_len
        self.alpha = alpha

        if self.L > self.T:
            raise ValueError(f"context_len={self.L} > series_len={self.T}")

        self._full = (self.L == self.T)
        self._wpb  = 1 if self._full else (self.T - self.L)  # items per series

    def __len__(self) -> int:
        return self.N * self._wpb

    def __getitem__(self, i: int):
        if self._full:
            s   = i
            t0  = 0
        else:
            s   = i // self._wpb
            w   = i  % self._wpb          # window index: target ends at t0+L
            t0  = w                       # window covers [t0, t0+L)

        series = self._series[s]          # (T,)
        tau    = int(self._tau[s])

        # Absolute positions in this window: t0, t0+1, ..., t0+L-1
        t_abs = np.arange(t0, t0 + self.L, dtype=np.float32)
        dt    = t_abs - tau
        labels = np.where(dt > 0, np.exp(-self.alpha * dt), 0.0).astype(np.float32)

        x = torch.from_numpy(series[t0 : t0 + self.L].copy()).unsqueeze(-1)  # (L, 1)
        d = torch.from_numpy(labels)                                           # (L,)
        return x, d


def make_detection_datasets(
    npz_path: str,
    context_len: int,
    val_frac: float = 0.3,
    alpha: float = 0.5,
):
    """
    Load an NPZ file and return (train_dataset, val_dataset, standardiser_info).
    Standardises y using train-split mean/std.

    Returns
    -------
    ds_train : SwitchDetectionDataset
    ds_val   : SwitchDetectionDataset
    info     : dict with keys 'mean', 'std', 'n_train', 'n_val'
    """
    meta = np.load(npz_path, allow_pickle=True)
    y = np.asarray(meta["y"], dtype=np.float32)
    states = np.asarray(meta["states"], dtype=np.int64)

    n = len(y)
    n_train = int(n * (1.0 - val_frac))
    n_val = n - n_train

    mean = float(y[:n_train].mean())
    std  = float(y[:n_train].std()) + 1e-8
    y_std = (y - mean) / std

    ds_train = SwitchDetectionDataset(y_std, states, context_len,
                                      start_t=context_len, end_t=n_train,
                                      alpha=alpha)
    ds_val   = SwitchDetectionDataset(y_std, states, context_len,
                                      start_t=n_train, end_t=n,
                                      alpha=alpha)
    info = {"mean": mean, "std": std, "n_train": n_train, "n_val": n_val}
    return ds_train, ds_val, info
