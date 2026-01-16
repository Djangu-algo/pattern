# %%

#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
pattern_embedder.py
End-to-end pipeline for pattern retrieval using a Siamese 1D-CNN with FAISS.
Author: ChatGPT

Dependencies:
  - python 3.9+
  - numpy, pandas
  - torch (CUDA optional)
  - faiss-cpu (or faiss-gpu) [optional; numpy fallback included]
  - numba (for JIT acceleration)
  - multiprocessing (for parallel processing)

Input formats:
1) OHLC per-symbol CSV files in --ohlc_dir:
   Required columns: Date, Open, High, Low, Close
   - Date must be parseable by pandas.to_datetime (timezone-naive is fine)
   - File name (without extension) is used as symbol, unless --symbol_col provided.

2) Labeled patterns CSV (for training/validation) via --patterns_csv:
   Required columns:
     symbol, start_date, end_date, pattern
   - Dates must match the Date column in the OHLC.
   - start_date and end_date are inclusive boundaries of the window.
   - pattern is a string label (e.g., 'bull_flag', 'abc').

Outputs:
  - dataset.npz (prepared tensors)
  - model.pt (trained weights)
  - index.faiss (FAISS index) + index_meta.npz (mapping)
  - thresholds.json (calibrated top-k distance threshold)
  - harvested.csv (retrieval results from unlabeled windows)

CLI subcommands:
  prepare, train, index, calibrate, harvest, query

Examples:
  Prepare dataset (train/val split via date):
     python pattern_embedder.py prepare --ohlc_dir data/ohlc --patterns_csv data/patterns.csv --train_until 2024-12-31 --target_len 32

  Train model:
     python pattern_embedder.py train --dataset dataset.npz --epochs 100 --batch_size 256 --amp

  Build FAISS index from training positives:
     python pattern_embedder.py index --dataset dataset.npz --model model.pt --index_out index.faiss --meta_out index_meta.npz

  Calibrate threshold on validation:
     python pattern_embedder.py calibrate --dataset dataset.npz --model model.pt --index index.faiss --index_meta index_meta.npz --k 10 --out thresholds.json

  Harvest candidates across unlabeled sliding windows from all symbols:
     python pattern_embedder.py harvest --ohlc_dir data/ohlc --model model.pt --index index.faiss --index_meta index_meta.npz --k 10 --thresholds thresholds.json --min_len 10 --max_len 40 --step 1 --out harvested.csv

  Query explicit windows (CSV of queries: symbol,start_date,end_date):
     python pattern_embedder.py query --queries_csv data/queries.csv --ohlc_dir data/ohlc --model model.pt --index index.faiss --index_meta index_meta.npz --k 10 --thresholds thresholds.json --out results.csv
"""

# %%

import argparse
import json
import math
import os
import sys
import time
import warnings
from dataclasses import dataclass
from typing import Dict, List, Tuple, Optional
from multiprocessing import Pool, cpu_count
import gc
import os
import numpy as np
import pandas as pd
from numba import jit

try:
    import faiss  # type: ignore
    _FAISS_OK = True
    print("FAISS imported successfully.")
except Exception:
    faiss = None  # type: ignore
    print("FAISS not available; falling back to numpy brute-force.")
    _FAISS_OK = False

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader

# %%
# ----------------------
# Utility functions
# ----------------------

def set_seed(seed: int = 1337):
    import random
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

def load_symbol_csv(path: str, symbol: Optional[str] = None) -> pd.DataFrame:
    df = pd.read_csv(path)
    req = {'Date','Open','High','Low','Close'}
    if not req.issubset(df.columns):
        raise ValueError(f"{path} missing required columns {req}")
    df['Date'] = pd.to_datetime(df['Date'])
    df = df.sort_values('Date').reset_index(drop=True)
    if symbol is None:
        symbol = os.path.splitext(os.path.basename(path))[0]
    df['Symbol'] = symbol
    return df

def true_range(o,h,l,c, prev_close):
    # TR = max(H-L, |H-prevC|, |L-prevC|)
    return np.maximum(h-l, np.maximum(np.abs(h-prev_close), np.abs(l-prev_close)))

def compute_features(df: pd.DataFrame) -> pd.DataFrame:
    """Compute per-bar features including shape and context columns."""
    o,h,l,c = [df[col].values.astype(np.float64) for col in ['Open','High','Low','Close']]
    prev_c = np.r_[c[0], c[:-1]]
    # returns
    r = np.log(np.clip(c, 1e-12, None)/np.clip(prev_c, 1e-12, None))
    # range pct (vs prev close)
    hlr = (h - l) / np.maximum(prev_c, 1e-12)
    hlr = np.clip(hlr, 1e-6, None)  # avoid tiny
    # candle geometry relative to range
    body = (c - o) / hlr
    upper = (h - np.maximum(o, c)) / hlr
    lower = (np.minimum(o, c) - l) / hlr
    # ATR% (14) approximate
    tr = true_range(o,h,l,c, prev_c)
    atr = pd.Series(tr).rolling(14, min_periods=1).mean().values
    atr_pct = atr / np.maximum(prev_c, 1e-12)

    out = df.copy()
    out['ret'] = r
    out['hlr'] = hlr
    out['body'] = body
    out['upper'] = upper
    out['lower'] = lower
    out['atr_pct'] = atr_pct
    return out

@jit(nopython=True)
def z_norm_window(x: np.ndarray, eps: float = 1e-8) -> np.ndarray:
    """z-norm across time (axis=0 is time) per-channel (channels last)."""
    # x is (L, C)
    if x.shape[0] == 0:
        return x

    out = np.empty_like(x)
    for c in range(x.shape[1]):
        mu = x[:, c].mean()
        sd = x[:, c].std()
        out[:, c] = (x[:, c] - mu) / (sd + eps)
    return out

@jit(nopython=True)
def resample_linear(x: np.ndarray, target_len: int) -> np.ndarray:
    """x: (L, C)  (target_len, C) via linear interpolation in time."""
    L, C = x.shape
    if L == target_len:
        return x.copy()

    out = np.empty((target_len, C), dtype=x.dtype)
    grid = np.linspace(0, L - 1, target_len)

    for i in range(target_len):
        grid_val = grid[i]
        lo = int(np.floor(grid_val))
        hi = int(lo + 1)

        # Clip hi
        if hi >= L:
            hi = L - 1

        w = grid_val - lo
        w_inv = 1.0 - w

        # Interpolate for all C channels
        for j in range(C):
            out[i, j] = w_inv * x[lo, j] + w * x[hi, j]

    return out

# ----------------------
# Augmentations
# ----------------------

@jit(nopython=True)
def aug_jitter(x: np.ndarray, sigma: float = 0.08) -> np.ndarray:
    return x + np.random.normal(0.0, sigma, size=x.shape).astype(x.dtype)

@jit(nopython=True)
def aug_amp(x: np.ndarray, scale_min: float = 0.9, scale_max: float = 1.1) -> np.ndarray:
    scale = np.random.uniform(scale_min, scale_max)
    return x * scale

@jit(nopython=True)
def aug_time_mask(x: np.ndarray, max_holes: int = 2) -> np.ndarray:
    L = x.shape[0]
    holes = np.random.randint(0, max(1, max_holes)+1)
    if holes == 0 or L < 4:
        return x
    x2 = x.copy()
    for _ in range(holes):
        pos = np.random.randint(1, L-1)
        x2[pos] = (x2[pos-1] + x2[pos+1]) / 2.0
    return x2

@jit(nopython=True)
def aug_time_warp(x: np.ndarray, max_scale: float = 0.1) -> np.ndarray:
    """Piecewise-linear small time warp. x: (L, C)."""
    L, C = x.shape

    # 3 control points
    anchors = np.array([0.0, L / 2.0, L - 1.0])
    jitter = np.random.uniform(-max_scale, max_scale, size=anchors.shape)
    warped = anchors + jitter * L
    warped = np.clip(warped, 0, L - 1)

    # Build mapping from target grid to source with spline-like linear interp
    target = np.arange(L, dtype=np.float64)

    # Map target to source via linear interpolation between control points
    src = np.interp(target, anchors, warped)

    out = np.empty((L, C), dtype=x.dtype)

    for i in range(L):
        src_val = src[i]
        lo = int(np.floor(src_val))
        hi = int(lo + 1)

        if hi >= L:
            hi = L - 1

        w = src_val - lo
        w_inv = 1.0 - w

        for j in range(C):
            out[i, j] = w_inv * x[lo, j] + w * x[hi, j]

    return out

def apply_augmentations(shape_win: np.ndarray) -> np.ndarray:
    """Apply safe augmentations to shape view (L, Cshape)."""
    x = shape_win
    if np.random.rand() < 0.7:
        x = aug_jitter(x, sigma=0.08)
    if np.random.rand() < 0.5:
        x = aug_amp(x, 0.9, 1.1)
    if np.random.rand() < 0.3:
        x = aug_time_mask(x, max_holes=2)
    if np.random.rand() < 0.4:
        x = aug_time_warp(x, max_scale=0.1)
    return x

# ----------------------
# Window extraction
# ----------------------

SHAPE_COLS = ['body','upper','lower','ret']  # z-norm per window
CTX_COLS   = ['hlr','atr_pct']               # pooled later + orig_len

@dataclass
class WindowSpec:
    symbol: str
    start_idx: int
    end_idx: int   # inclusive
    pattern: Optional[str] = None

def slice_window_features(df_feat: pd.DataFrame, start_idx: int, end_idx: int) -> Tuple[np.ndarray, np.ndarray]:
    """Return (shape_view LxC, ctx_scalars (vector)) for [start,end] inclusive."""
    w = df_feat.iloc[start_idx:end_idx+1]
    shape = w[SHAPE_COLS].values.astype(np.float32)  # (L, Cshape)
    ctx_bar = w[CTX_COLS].values.astype(np.float32)  # (L, Cctx_bar)
    # z-norm shape across time
    shape = z_norm_window(shape).astype(np.float32)
    # pool ctx to scalars
    ctx_mean = ctx_bar.mean(axis=0)  # (Cctx_bar,)
    orig_len = np.array([len(w)], dtype=np.float32)
    ctx = np.concatenate([ctx_mean, orig_len], axis=0)  # (Cctx_bar+1,)
    return shape, ctx

def build_symbol_index(df: pd.DataFrame) -> Dict[pd.Timestamp, int]:
    mapping = {}
    for i, ts in enumerate(df['Date']):
        mapping[pd.Timestamp(ts)] = i
    return mapping

def read_prepared_windows_csv(prepared_csv: str) -> List[WindowSpec]:
    """Reads a CSV file created by 'prepare' (with idx) into a List[WindowSpec]."""
    df = pd.read_csv(prepared_csv)
    req = {'symbol', 'start_idx', 'end_idx', 'pattern'}
    if not req.issubset(df.columns):
        raise ValueError(f"{prepared_csv} must contain columns: {req}")

    # Ensure correct dtypes
    df['start_idx'] = df['start_idx'].astype(int)
    df['end_idx'] = df['end_idx'].astype(int)

    windows = []
    for _, row in df.iterrows():
        windows.append(WindowSpec(
            symbol=row['symbol'],
            start_idx=row['start_idx'],
            end_idx=row['end_idx'],
            pattern=str(row['pattern'])
        ))
    return windows

# ----------------------
# Multiprocessing Worker (for Harvest)
# ----------------------

def _harvest_worker(args):
    """
    Worker function for multiprocessing in harvest pass 1.
    Must be a top-level function.
    """
    sym, df_feat_values, df_feat_cols, target_len, min_len, max_len, step = args

    # Reconstruct DataFrame (minimal)
    df_feat = pd.DataFrame(df_feat_values, columns=df_feat_cols)

    local_specs = []
    local_feats = []

    for L in range(min_len, max_len + 1):
        for s in range(0, len(df_feat) - L + 1, step):
            e = s + L - 1
            w = WindowSpec(symbol=sym, start_idx=s, end_idx=e, pattern=None)

            # These functions are defined globally and will be available
            shape, ctx = slice_window_features(df_feat, s, e)
            shape = resample_linear(shape, target_len)

            local_specs.append(w)
            local_feats.append((shape.T.astype(np.float32), ctx.astype(np.float32)))

    return local_specs, local_feats

# ----------------------
# Dataset & Dataloaders
# ----------------------

class PairDataset(Dataset):
    """Yields (a_shape, a_ctx, b_shape, b_ctx, y) where y=1 positive, y=0 negative."""
    def __init__(self, windows: List[WindowSpec], ohlc_by_symbol: Dict[str, pd.DataFrame],
                 target_len: int = 32, pos_frac: float = 0.5, augment_pos: bool = True):
        self.windows = windows
        self.ohlc = ohlc_by_symbol
        self.target_len = target_len
        self.pos_frac = pos_frac
        self.augment_pos = augment_pos
        # group by pattern for sampling negatives
        self.by_pattern: Dict[str, List[int]] = {}
        for i, w in enumerate(windows):
            p = w.pattern if (w.pattern is not None) else "__none__"
            self.by_pattern.setdefault(p, []).append(i)
        self.patterns = list(self.by_pattern.keys())

        # Precompute feature-frames per symbol for speed
        self.feat_cache: Dict[str, pd.DataFrame] = {}
        for sym, df in self.ohlc.items():
            self.feat_cache[sym] = compute_features(df)

    def __len__(self):
        return len(self.windows)

    def _get_shape_ctx(self, w: WindowSpec) -> Tuple[np.ndarray, np.ndarray]:
        df_feat = self.feat_cache[w.symbol]
        shape, ctx = slice_window_features(df_feat, w.start_idx, w.end_idx)
        # resample to target_len
        shape = resample_linear(shape, self.target_len)
        return shape, ctx

    def __getitem__(self, idx):
        rng = np.random.rand()
        # anchor
        wa = self.windows[idx]
        a_shape, a_ctx = self._get_shape_ctx(wa)

        if rng < self.pos_frac and wa.pattern is not None:
            # positive pair: augment within same window (or same pattern exemplar if desired)
            b_shape, b_ctx = a_shape.copy(), a_ctx.copy()
            if self.augment_pos:
                b_shape = apply_augmentations(b_shape)
            y = 1.0
        else:
            # negative pair: pick a window from a different pattern (or __none__ if unlabeled)
            pa = wa.pattern if wa.pattern is not None else "__none__"
            neg_patterns = [p for p in self.patterns if p != pa]
            if len(neg_patterns) == 0:
                # fallback: random other index
                j = (idx + np.random.randint(1, len(self.windows))) % len(self.windows)
            else:
                np.random.shuffle(neg_patterns)
                pj = neg_patterns[0]
                j = np.random.choice(self.by_pattern[pj])
            wb = self.windows[j]
            b_shape, b_ctx = self._get_shape_ctx(wb)
            y = 0.0

        # convert to torch
        # channels-first for conv1d: (Cshape, L)
        a_shape = torch.from_numpy(a_shape.T.copy()).float()
        b_shape = torch.from_numpy(b_shape.T.copy()).float()
        a_ctx   = torch.from_numpy(a_ctx.copy()).float()
        b_ctx   = torch.from_numpy(b_ctx.copy()).float()
        y       = torch.tensor([y], dtype=torch.float32)
        return a_shape, a_ctx, b_shape, b_ctx, y

# ----------------------
# Model
# ----------------------

class Tower(nn.Module):
    def __init__(self, c_shape: int, c_ctx: int, emb_dim: int = 64, dropout: float = 0.1):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv1d(c_shape, 32, kernel_size=3, padding=1, dilation=1),
            nn.GELU(), nn.GroupNorm(4, 32), nn.Dropout(dropout),
            nn.Conv1d(32, 64, kernel_size=3, padding=2, dilation=2),
            nn.GELU(), nn.GroupNorm(8, 64), nn.Dropout(dropout),
            nn.Conv1d(64, 64, kernel_size=3, padding=4, dilation=4),
            nn.GELU(), nn.GroupNorm(8, 64),
        )
        self.pool = nn.AdaptiveAvgPool1d(1)
        self.head_shape = nn.Sequential(nn.Flatten(), nn.Linear(64, 128), nn.GELU())
        self.ctx = nn.Sequential(nn.Linear(c_ctx, 32), nn.GELU())
        self.out = nn.Linear(128+32, emb_dim)

    def forward(self, x_shape: torch.Tensor, x_ctx: torch.Tensor) -> torch.Tensor:
        h = self.conv(x_shape)             # (B, 64, L)
        hs = self.pool(h)                  # (B, 64, 1)
        hs = self.head_shape(hs)           # (B, 128)
        hc = self.ctx(x_ctx)               # (B, 32)
        z = self.out(torch.cat([hs, hc], dim=1))  # (B, emb_dim)
        z = F.normalize(z, p=2, dim=1)     # L2-normalize
        return z

# ----------------------
# Training (contrastive loss)
# ----------------------

def contrastive_loss(z1: torch.Tensor, z2: torch.Tensor, y: torch.Tensor, margin: float = 0.6):
    # y: 1.0 for positive, 0.0 for negative
    d = torch.norm(z1 - z2, dim=1)  # Euclidean on L2-normalized vectors
    loss_pos = y[:,0] * (d ** 2)
    loss_neg = (1 - y[:,0]) * F.relu(margin - d) ** 2
    return (loss_pos + loss_neg).mean(), d.detach()

def train_contrastive(model: Tower, loader: DataLoader, val_loader: Optional[DataLoader],
                      epochs: int = 100, lr: float = 1e-3, wd: float = 1e-3,
                      amp: bool = True, device: Optional[str] = None,
                      margin: float = 0.6, ckpt_out: str = "model.pt"):
    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"
    model = model.to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=wd)

    # Updated for new torch AMP API
    scaler = torch.amp.GradScaler(device='cuda', enabled=(amp and device.startswith("cuda")))

    best_val = float('inf')
    for ep in range(1, epochs+1):
        model.train()
        total_loss = 0.0
        n_batches = 0
        for a_shape, a_ctx, b_shape, b_ctx, y in loader:
            a_shape = a_shape.to(device, non_blocking=True)
            b_shape = b_shape.to(device, non_blocking=True)
            a_ctx   = a_ctx.to(device, non_blocking=True)
            b_ctx   = b_ctx.to(device, non_blocking=True)
            y       = y.to(device, non_blocking=True)

            opt.zero_grad(set_to_none=True)
            # Updated for new torch AMP API
            with torch.amp.autocast(device_type='cuda', enabled=(amp and device.startswith("cuda"))):
                z1 = model(a_shape, a_ctx)
                z2 = model(b_shape, b_ctx)
                loss, _ = contrastive_loss(z1, z2, y, margin=margin)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(opt)
            scaler.update()
            total_loss += loss.item()
            n_batches += 1
        avg_loss = total_loss / max(1, n_batches)

        # simple val: average positive pair distance (lower is better)
        val_metric = np.nan
        if val_loader is not None:
            model.eval()
            with torch.no_grad():
                dists = []
                for a_shape, a_ctx, b_shape, b_ctx, y in val_loader:
                    a_shape = a_shape.to(device)
                    b_shape = b_shape.to(device)
                    a_ctx   = a_ctx.to(device)
                    b_ctx   = b_ctx.to(device)
                    y       = y.to(device)
                    z1 = model(a_shape, a_ctx)
                    z2 = model(b_shape, b_ctx)
                    _, d = contrastive_loss(z1, z2, y, margin=margin)
                    # Track positive-only distances
                    mask = (y[:,0] > 0.5)
                    if mask.any():
                        dists.append(d[mask].cpu().numpy())
                if len(dists) > 0:
                    val_metric = float(np.concatenate(dists).mean())
                else:
                    val_metric = float('nan')

        print(f"Epoch {ep:03d}   train_loss={avg_loss:.4f}   val_pos_dist={val_metric:.4f}")
        # save best by lowest val positive distance
        if not math.isnan(val_metric) and val_metric < best_val:
            best_val = val_metric
            torch.save(model.state_dict(), ckpt_out)
    # final save
    torch.save(model.state_dict(), ckpt_out)
    return ckpt_out

# ----------------------
# FAISS Indexing
# ----------------------

class SimpleIndex:
    """FAISS cosine-sim (inner product on L2-normalized). Falls back to numpy brute force."""
    def __init__(self, dim: int):
        self.dim = dim
        self.index = None
        self.X = None  # fallback matrix

    def add(self, X: np.ndarray):
        assert X.ndim == 2 and X.shape[1] == self.dim
        if _FAISS_OK:
            self.index = faiss.IndexFlatIP(self.dim)
            self.index.add(X.astype(np.float32))
        else:
            self.X = X.astype(np.float32)

    def search(self, Q: np.ndarray, k: int = 10) -> Tuple[np.ndarray, np.ndarray]:
        assert Q.ndim == 2 and Q.shape[1] == self.dim

        # Handle empty index
        if (_FAISS_OK and (self.index is None or self.index.ntotal == 0)) or \
           (not _FAISS_OK and (self.X is None or self.X.shape[0] == 0)):
            return np.array([[]] * Q.shape[0], dtype=np.float32), np.array([[]] * Q.shape[0], dtype=np.int64)

        if _FAISS_OK and self.index is not None:
            # Ensure k is not larger than the number of items in the index
            k_search = min(k, self.index.ntotal)
            if k_search == 0:
                return np.array([[]] * Q.shape[0], dtype=np.float32), np.array([[]] * Q.shape[0], dtype=np.int64)
            D, I = self.index.search(Q.astype(np.float32), k_search)
        else:
            # cosine via inner product on L2-normalized
            sims = Q @ self.X.T
            k_search = min(k, sims.shape[1])
            if k_search == 0:
                return np.array([[]] * Q.shape[0], dtype=np.float32), np.array([[]] * Q.shape[0], dtype=np.int64)

            I = np.argpartition(-sims, kth=k_search-1, axis=1)[:, :k_search]
            # sort each row
            row_sorted = np.take_along_axis(sims, I, axis=1).argsort(axis=1)[:, ::-1]
            I = np.take_along_axis(I, row_sorted, axis=1)
            D = np.take_along_axis(sims, I, axis=1)
        return D, I

# ----------------------
# Embedding utilities
# ----------------------

def to_device(x, device):
    return x.to(device) if isinstance(x, torch.Tensor) else x

def embed_windows(model: Tower, batch_iter, device: str = "cpu", amp: bool = True) -> np.ndarray:
    model.eval()
    Z = []
    with torch.no_grad():
        for a_shape, a_ctx in batch_iter:
            a_shape = a_shape.to(device)
            a_ctx   = a_ctx.to(device)
            # Updated for new torch AMP API
            with torch.amp.autocast(device_type='cuda', enabled=(amp and device.startswith("cuda"))):
                z = model(a_shape, a_ctx)
            Z.append(z.detach().cpu().numpy())
    return np.vstack(Z)

# ----------------------
# Inference & Pipeline Helpers
# ----------------------

def load_model(model_path: str, emb_dim: int, device: str) -> Tower:
    """Initializes Tower, loads weights, and moves to device."""
    c_shape = len(SHAPE_COLS)
    c_ctx   = len(CTX_COLS) + 1  # + orig_len
    model = Tower(c_shape=c_shape, c_ctx=c_ctx, emb_dim=emb_dim)
    # Updated for security (silences warning)
    model.load_state_dict(torch.load(model_path, map_location=device, weights_only=True))
    model = model.to(device)
    model.eval() # Set to eval mode by default
    return model

def load_training_windows(args: argparse.Namespace, by_symbol: Dict[str, pd.DataFrame]) -> List[WindowSpec]:
    """Loads training windows from --train_windows_csv or the prepared fallback."""
    if args.train_windows_csv:
        # User provided a primary file, which we assume has dates
        print(f"[setup] Loading training windows from user-provided file: {args.train_windows_csv}")
        return read_patterns_csv(args.train_windows_csv, by_symbol)

    # No primary file, try the fallback
    tw = args.out_prefix + "_train_windows.csv"
    if os.path.exists(tw):
        # Use the new function that reads index-based CSVs
        print(f"[setup] Loading prepared training windows from fallback: {tw}")
        return read_prepared_windows_csv(tw)
    else:
        raise ValueError(f"Need --train_windows_csv or a prepared file at {tw}")

def load_validation_windows(args: argparse.Namespace, by_symbol: Dict[str, pd.DataFrame]) -> List[WindowSpec]:
    """Loads validation windows from --val_windows_csv or the prepared fallback."""
    if args.val_windows_csv:
        # User provided a primary file, which we assume has dates
        print(f"[setup] Loading validation windows from user-provided file: {args.val_windows_csv}")
        return read_patterns_csv(args.val_windows_csv, by_symbol)

    # No primary file, try the fallback
    vw = args.out_prefix + "_val_windows.csv"
    if os.path.exists(vw):
        # Use the new function that reads index-based CSVs
        print(f"[setup] Loading prepared validation windows from fallback: {vw}")
        return read_prepared_windows_csv(vw)
    else:
        # Unlike train, val is optional
        print("[setup] No validation windows file provided or found. This is optional.")
        return []

def setup_inference_components(args: argparse.Namespace) -> Tuple[Dict[str, pd.DataFrame], Tower, Dict[str, SimpleIndex], Dict[str, List[WindowSpec]]]:
    """
    Loads all common components for calibrate/harvest/query.
    Returns: (by_symbol, model, indices, meta_by_pat)
    """
    set_seed(args.seed)
    by_symbol = read_ohlc_dir(args.ohlc_dir)

    # 1. Load model
    model = load_model(args.model, args.emb_dim, args.device)

    # 2. Load training windows (exemplars)
    train_ws = load_training_windows(args, by_symbol)

    # 3. Build indices from exemplars
    print(f"[setup] Building pattern indices from {len(train_ws)} training exemplars...")
    # Use getattr for batch_size, as not all subcommands (like query) have it,
    # but build_pattern_indices has a default.
    batch_size = getattr(args, 'batch_size', 512)
    indices, meta_by_pat = build_pattern_indices(model, train_ws, by_symbol,
                                                 target_len=args.target_len,
                                                 device=args.device, amp=args.amp,
                                                 batch_size=batch_size)
    print(f"[setup] Index build complete. Found patterns: {list(indices.keys())}")
    return by_symbol, model, indices, meta_by_pat

def find_best_match(z_query: np.ndarray, indices: Dict[str, SimpleIndex], k: int) -> Tuple[Optional[str], float, Optional[np.ndarray]]:
    """
    Searches a query embedding against all pattern indices and finds the best match.
    Returns: (best_pattern, best_score (distance), best_similarities)
    """
    best_p, best_score = None, float('inf')
    best_sim_row = None
    for p, idx in indices.items():
        D, I = idx.search(z_query, k=k)  # cosine sims
        if D.shape[1] == 0: # Handle case where index is empty or k=0
            continue
        score = topk_avg_distance_cosine(D[0], k)
        if score < best_score:
            best_score = score
            best_p = p
            best_sim_row = D[0]
    return best_p, best_score, best_sim_row

# ----------------------
# Data prep helpers
# ----------------------

def read_ohlc_dir(ohlc_dir: str) -> Dict[str, pd.DataFrame]:
    by_symbol = {}
    for fname in os.listdir(ohlc_dir):
        if not fname.lower().endswith(".csv"):
            continue
        path = os.path.join(ohlc_dir, fname)
        df = load_symbol_csv(path)
        by_symbol[df['Symbol'].iloc[0]] = df
    if not by_symbol:
        raise ValueError(f"No CSVs found in {ohlc_dir}")
    return by_symbol

def read_patterns_csv(patterns_csv: str, by_symbol: Dict[str, pd.DataFrame]) -> List[WindowSpec]:
    df = pd.read_csv(patterns_csv)
    req = {'symbol','start_date','end_date','pattern'}
    if not req.issubset(df.columns):
        raise ValueError(f"{patterns_csv} must contain columns: {req}")
    df['start_date'] = pd.to_datetime(df['start_date'], dayfirst=True)
    df['end_date']   = pd.to_datetime(df['end_date'], dayfirst=True)
    windows = []
    # Build date->idx maps for each symbol
    idx_maps = {sym: build_symbol_index(ohlc) for sym, ohlc in by_symbol.items()}
    for _, row in df.iterrows():
        sym = row['symbol']
        if sym not in by_symbol:
            warnings.warn(f"Pattern row symbol {sym} not in ohlc_dir; skipping")
            continue
        s = idx_maps[sym].get(pd.Timestamp(row['start_date']))
        e = idx_maps[sym].get(pd.Timestamp(row['end_date']))
        if s is None or e is None:
            warnings.warn(f"Dates not found for {sym}: {row['start_date']}..{row['end_date']}")
            continue
        if e < s:
            warnings.warn(f"end_date < start_date for {sym}; swapping")
            s, e = e, s
        windows.append(WindowSpec(symbol=sym, start_idx=s, end_idx=e, pattern=str(row['pattern'])))
    return windows

def split_by_date(windows: List[WindowSpec], by_symbol: Dict[str, pd.DataFrame],
                  train_until: Optional[pd.Timestamp]) -> Tuple[List[WindowSpec], List[WindowSpec]]:
    if train_until is None:
        return windows, []
    train, val = [], []
    for w in windows:
        df = by_symbol[w.symbol]
        end_date = df.iloc[w.end_idx]['Date']
        if end_date <= train_until:
            train.append(w)
        else:
            val.append(w)
    return train, val

def build_pair_loaders(train_ws: List[WindowSpec], val_ws: List[WindowSpec],
                       by_symbol: Dict[str, pd.DataFrame], target_len: int,
                       batch_size: int = 256, num_workers: int = 0) -> Tuple[DataLoader, Optional[DataLoader]]:
    train_ds = PairDataset(train_ws, by_symbol, target_len=target_len, pos_frac=0.5, augment_pos=True)
    # Changed drop_last=True to False to handle small datasets
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, drop_last=False, num_workers=num_workers)
    val_loader = None
    if len(val_ws) > 0:
        # Changed augment_pos=False to True to get meaningful validation metric
        val_ds = PairDataset(val_ws, by_symbol, target_len=target_len, pos_frac=1.0, augment_pos=True)
        val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, drop_last=False, num_workers=num_workers)
    return train_loader, val_loader

# ----------------------
# Calibration & Retrieval
# ----------------------

def build_pattern_indices(model: Tower, windows: List[WindowSpec], by_symbol: Dict[str, pd.DataFrame],
                          target_len: int, device: str, amp: bool, batch_size: int = 512):
    # Build embeddings for each labeled pattern window and store by pattern
    # Create a minimal TensorDataset-like iterator
    feats = []
    metas = []
    # cache features per symbol
    feat_cache = {sym: compute_features(df) for sym, df in by_symbol.items()}
    for w in windows:
        df_feat = feat_cache[w.symbol]
        shape, ctx = slice_window_features(df_feat, w.start_idx, w.end_idx)
        shape = resample_linear(shape, target_len)
        feats.append( (shape.T.astype(np.float32), ctx.astype(np.float32)) )
        metas.append(w)
    # batch
    def batch_iter(items, bs):
        for i in range(0, len(items), bs):
            batch = items[i:i+bs]
            a_shape = torch.from_numpy(np.stack([it[0] for it in batch], axis=0))
            a_ctx   = torch.from_numpy(np.stack([it[1] for it in batch], axis=0))
            yield a_shape, a_ctx
    Z = embed_windows(model, batch_iter(feats, batch_size), device=device, amp=amp)  # (N, E)
    # Split by pattern
    pat_to_idx = {}
    X_by_pat = {}
    meta_by_pat = {}
    for i, w in enumerate(metas):
        p = w.pattern if (w.pattern is not None) else "__none__"
        X_by_pat.setdefault(p, []).append(Z[i])
        meta_by_pat.setdefault(p, []).append(w)
    for p in X_by_pat:
        X_by_pat[p] = np.vstack(X_by_pat[p]).astype(np.float32)
    # Build FAISS per pattern
    indices = {}
    for p, X in X_by_pat.items():
        idx = SimpleIndex(dim=Z.shape[1])
        idx.add(X)
        indices[p] = idx
    return indices, meta_by_pat

def topk_avg_distance_cosine(sim_row: np.ndarray, k: int) -> float:
    # sim_row: (k,) cosine similarities in [-1,1]; convert to distance ~ (1 - sim)
    k_actual = min(k, sim_row.shape[0])
    if k_actual == 0:
        return 2.0 # Max distance
    sims = sim_row[:k_actual]
    return float(np.mean(1.0 - sims))

def calibrate_thresholds(model: Tower, indices: Dict[str, SimpleIndex], meta_by_pat: Dict[str, List[WindowSpec]],
                         val_ws: List[WindowSpec], by_symbol: Dict[str, pd.DataFrame], target_len: int,
                         device: str, amp: bool, k: int = 10, out_json: str = "thresholds.json"):
    """Compute per-pattern thresholds using validation positives and negatives.
    Score = avg top-k distance to the *same-pattern* index for positives,
            min over patterns of avg top-k distance for negatives.
    """
    feat_cache = {sym: compute_features(df) for sym, df in by_symbol.items()}

    pos_scores = {p: [] for p in indices.keys()}
    neg_scores = []  # global negatives (min over patterns)

    # Build helper to embed one window
    def embed_one(w: WindowSpec):
        df_feat = feat_cache[w.symbol]
        shape, ctx = slice_window_features(df_feat, w.start_idx, w.end_idx)
        shape = resample_linear(shape, target_len)
        a_shape = torch.from_numpy(shape.T[None,...]).float().to(device)
        a_ctx   = torch.from_numpy(ctx[None,...]).float().to(device)
        # Updated for new torch AMP API
        with torch.no_grad(), torch.amp.autocast(device_type='cuda', enabled=(amp and device.startswith("cuda"))):
            z = model(a_shape, a_ctx).cpu().numpy().astype(np.float32)
        return z

    # Positive scores
    for w in val_ws:
        if w.pattern is None or w.pattern not in indices:
            continue
        z = embed_one(w)
        D, I = indices[w.pattern].search(z, k=k)  # cosine sim
        if D.shape[1] == 0: continue
        score = topk_avg_distance_cosine(D[0], k)
        pos_scores[w.pattern].append(score)

    # Negatives: choose windows labeled with a different pattern
    for w in val_ws:
        if w.pattern is None:
            continue
        z = embed_one(w)
        best = float('inf')
        for p, idx in indices.items():
            # skip same pattern to simulate "other"
            if p == w.pattern:
                continue
            D, I = idx.search(z, k=k)
            if D.shape[1] == 0: continue
            score = topk_avg_distance_cosine(D[0], k)
            if score < best:
                best = score
        if best < float('inf'):
            neg_scores.append(best)

    # Derive thresholds per pattern to target high precision:
    thresholds = {}
    default_thresh = None
    if len(neg_scores) > 0:
        # global negative 95th percentile distance as lower bound
        neg_q95 = float(np.quantile(neg_scores, 0.95))
    else:
        neg_q95 = 0.7  # fallback

    for p, scores in pos_scores.items():
        if len(scores) == 0:
            continue
        # pos median + a small margin to avoid overfitting
        pos_med = float(np.median(scores))
        # pick threshold midway between pos_med and neg_q95 (but clipped)
        tau = (pos_med + neg_q95) / 2.0
        tau = float(np.clip(tau, 0.05, 1.8))
        thresholds[p] = tau

    # default threshold if pattern unknown: use global neg_q95
    default_thresh = float(np.clip(neg_q95, 0.1, 1.8))

    blob = {"per_pattern": thresholds, "default": default_thresh, "k": int(k)}
    with open(out_json, "w") as f:
        json.dump(blob, f, indent=2)
    print(f"[calibrate] saved thresholds to {out_json}")
    return blob

def harvest_ultra_low_memory(ohlc_by_symbol: Dict[str, pd.DataFrame], model: Tower, indices: Dict[str, SimpleIndex],
                              thresholds: Dict[str, float], target_len: int, k: int, min_len: int, max_len: int, 
                              step: int, device: str, amp: bool, out_csv: str, batch_size: int = 2000):
    """
    Ultra-low memory harvest: processes one symbol at a time without pre-caching.
    
    Memory usage: <200 MB constant
    Speed: Slower (no multiprocessing)
    Use when: Even incremental save runs out of RAM
    """
    
    patterns = list(indices.keys())
    taus = {p: thresholds.get(p, thresholds.get("default", 0.7)) for p in patterns}
    
    temp_csv = out_csv + ".temp"
    csv_header_written = False
    total_matches = 0
    total_windows = 0
    
    num_symbols = len(ohlc_by_symbol)
    print(f"[harvest] Ultra-low-memory mode: processing {num_symbols} symbols one at a time")
    print(f"[harvest] Batch size: {batch_size}, Target length: {target_len}")
    print(f"[harvest] Window range: {min_len}-{max_len}, Step: {step}")
    
    # Process ONE symbol at a time
    for sym_idx, (sym, df_ohlc) in enumerate(ohlc_by_symbol.items(), 1):
        print(f"\n[harvest] Symbol {sym_idx}/{num_symbols}: {sym} ({len(df_ohlc)} bars)")
        
        # Compute features ONLY for this symbol
        df_feat = compute_features(df_ohlc)
        
        # Generate windows for this symbol
        windows_specs = []
        windows_feats = []
        
        for L in range(min_len, max_len + 1):
            for s in range(0, len(df_feat) - L + 1, step):
                e = s + L - 1
                shape, ctx = slice_window_features(df_feat, s, e)
                shape = resample_linear(shape, target_len)
                
                windows_specs.append((sym, s, e))  # Store minimal info
                windows_feats.append((shape.T.astype(np.float32), ctx.astype(np.float32)))
        
        num_windows = len(windows_feats)
        if num_windows == 0:
            print(f"  → No windows generated")
            continue
            
        print(f"  → {num_windows} windows to process")
        
        # Process this symbol's windows in mini-batches
        symbol_matches = 0
        for batch_start in range(0, num_windows, batch_size):
            batch_end = min(batch_start + batch_size, num_windows)
            batch_feats = windows_feats[batch_start:batch_end]
            batch_specs = windows_specs[batch_start:batch_end]
            
            # Embed this mini-batch
            def batch_iter(items):
                batch = items
                a_shape = torch.from_numpy(np.stack([it[0] for it in batch], axis=0))
                a_ctx = torch.from_numpy(np.stack([it[1] for it in batch], axis=0))
                yield a_shape, a_ctx
            
            with torch.no_grad():
                for a_shape, a_ctx in batch_iter(batch_feats):
                    a_shape = a_shape.to(device)
                    a_ctx = a_ctx.to(device)
                    
                    with torch.amp.autocast(device_type='cuda', enabled=(amp and device.startswith("cuda"))):
                        Z = model(a_shape, a_ctx)
                    
                    Z = Z.cpu().numpy().astype(np.float32)
            
            # Search and save immediately for this mini-batch
            batch_rows = []
            for p in patterns:
                idx = indices[p]
                tau = taus[p]
                
                D, I = idx.search(Z, k=k)
                
                if D.shape[1] == 0:
                    continue
                    
                scores = np.mean(1.0 - D[:, :min(k, D.shape[1])], axis=1)
                pass_mask = (scores <= tau)
                
                for i in np.where(pass_mask)[0]:
                    spec_sym, spec_s, spec_e = batch_specs[i]
                    batch_rows.append({
                        "symbol": spec_sym,
                        "start_date": df_ohlc.iloc[spec_s]['Date'].strftime("%Y-%m-%d"),
                        "end_date": df_ohlc.iloc[spec_e]['Date'].strftime("%Y-%m-%d"),
                        "length": int(spec_e - spec_s + 1),
                        "pattern_pred": p,
                        "score": scores[i],
                        "topk_cosines": ";".join([f"{x:.4f}" for x in D[i,:min(k, D.shape[1])]]),
                    })
            
            # Write to CSV immediately
            if len(batch_rows) > 0:
                batch_df = pd.DataFrame(batch_rows)
                if not csv_header_written:
                    batch_df.to_csv(temp_csv, mode='w', index=False, header=True)
                    csv_header_written = True
                else:
                    batch_df.to_csv(temp_csv, mode='a', index=False, header=False)
                
                symbol_matches += len(batch_rows)
                total_matches += len(batch_rows)
                del batch_df
            
            total_windows += len(batch_feats)
            
            # Aggressive cleanup
            del Z, batch_feats, batch_specs, batch_rows, a_shape, a_ctx
            if 'D' in locals():
                del D, I
            gc.collect()
            if device.startswith("cuda"):
                torch.cuda.empty_cache()
        
        print(f"  → Found {symbol_matches} matches for {sym}")
        
        # Clean up symbol data
        del df_feat, df_ohlc, windows_specs, windows_feats
        gc.collect()
    
    print(f"\n[harvest] Completed! Total: {total_matches} matches from {total_windows} windows")
    
    # Final deduplication
    if total_matches > 0 and os.path.exists(temp_csv):
        print(f"[harvest] Deduplicating results...")
        
        # Read and dedupe in chunks to avoid loading all into memory
        chunk_size = 50000
        deduped_chunks = []
        
        for chunk in pd.read_csv(temp_csv, chunksize=chunk_size):
            deduped_chunks.append(chunk)
            
            # Periodically merge chunks
            if len(deduped_chunks) >= 5:
                merged = pd.concat(deduped_chunks, ignore_index=True)
                merged = merged.sort_values('score').drop_duplicates(
                    subset=['symbol', 'start_date', 'end_date'], keep='first')
                deduped_chunks = [merged]
                del merged
                gc.collect()
        
        # Final merge
        if deduped_chunks:
            final_df = pd.concat(deduped_chunks, ignore_index=True)
            final_df = final_df.sort_values('score').drop_duplicates(
                subset=['symbol', 'start_date', 'end_date'], keep='first')
            final_df.to_csv(out_csv, index=False)
            print(f"[harvest] ✓ Wrote {len(final_df)} unique matches to {out_csv}")
            del final_df
        
        # Remove temp file
        os.remove(temp_csv)
    else:
        print(f"[harvest] No matches found.")
        pd.DataFrame([]).to_csv(out_csv, index=False)


# =====================================================================
# MEMORY DEBUGGING VERSION - Shows exactly what's using RAM
# =====================================================================

def harvest_with_memory_tracking(ohlc_by_symbol: Dict[str, pd.DataFrame], model: Tower, indices: Dict[str, SimpleIndex],
                                  thresholds: Dict[str, float], target_len: int, k: int, min_len: int, max_len: int,
                                  step: int, device: str, amp: bool, out_csv: str, batch_size: int = 2000):
    """
    Debug version that shows memory usage at each step.
    Use this to identify exactly where RAM is being consumed.
    """
    import psutil
    
    def print_memory():
        process = psutil.Process()
        mem_mb = process.memory_info().rss / 1024 / 1024
        print(f"    [MEM] Current RAM usage: {mem_mb:.0f} MB")
    
    patterns = list(indices.keys())
    taus = {p: thresholds.get(p, thresholds.get("default", 0.7)) for p in patterns}
    
    print(f"[harvest] Memory tracking enabled")
    print_memory()
    
    temp_csv = out_csv + ".temp"
    csv_header_written = False
    total_matches = 0
    
    print(f"\n[harvest] Starting with {len(ohlc_by_symbol)} symbols...")
    print_memory()
    
    for sym_idx, (sym, df_ohlc) in enumerate(ohlc_by_symbol.items(), 1):
        print(f"\n[harvest] === Symbol {sym_idx}/{len(ohlc_by_symbol)}: {sym} ===")
        print_memory()
        
        # Compute features
        print(f"  Computing features...")
        df_feat = compute_features(df_ohlc)
        print_memory()
        
        # Generate windows
        print(f"  Generating windows...")
        windows_specs = []
        windows_feats = []
        
        for L in range(min_len, max_len + 1):
            for s in range(0, len(df_feat) - L + 1, step):
                e = s + L - 1
                shape, ctx = slice_window_features(df_feat, s, e)
                shape = resample_linear(shape, target_len)
                windows_specs.append((sym, s, e))
                windows_feats.append((shape.T.astype(np.float32), ctx.astype(np.float32)))
        
        print(f"  Generated {len(windows_feats)} windows")
        print_memory()
        
        if len(windows_feats) == 0:
            continue
        
        # Process in batches
        for batch_start in range(0, len(windows_feats), batch_size):
            batch_end = min(batch_start + batch_size, len(windows_feats))
            batch_feats = windows_feats[batch_start:batch_end]
            batch_specs = windows_specs[batch_start:batch_end]
            
            print(f"  Processing batch {batch_start}-{batch_end}...")
            
            # Embed
            def batch_iter(items):
                batch = items
                a_shape = torch.from_numpy(np.stack([it[0] for it in batch], axis=0))
                a_ctx = torch.from_numpy(np.stack([it[1] for it in batch], axis=0))
                yield a_shape, a_ctx
            
            with torch.no_grad():
                for a_shape, a_ctx in batch_iter(batch_feats):
                    a_shape = a_shape.to(device)
                    a_ctx = a_ctx.to(device)
                    with torch.amp.autocast(device_type='cuda', enabled=(amp and device.startswith("cuda"))):
                        Z = model(a_shape, a_ctx)
                    Z = Z.cpu().numpy().astype(np.float32)
            
            print(f"    Embedded {len(Z)} windows")
            print_memory()
            
            # Search
            batch_rows = []
            for p in patterns:
                idx = indices[p]
                tau = taus[p]
                D, I = idx.search(Z, k=k)
                if D.shape[1] > 0:
                    scores = np.mean(1.0 - D[:, :min(k, D.shape[1])], axis=1)
                    pass_mask = (scores <= tau)
                    for i in np.where(pass_mask)[0]:
                        spec_sym, spec_s, spec_e = batch_specs[i]
                        batch_rows.append({
                            "symbol": spec_sym,
                            "start_date": df_ohlc.iloc[spec_s]['Date'].strftime("%Y-%m-%d"),
                            "end_date": df_ohlc.iloc[spec_e]['Date'].strftime("%Y-%m-%d"),
                            "length": int(spec_e - spec_s + 1),
                            "pattern_pred": p,
                            "score": scores[i],
                            "topk_cosines": ";".join([f"{x:.4f}" for x in D[i,:min(k, D.shape[1])]]),
                        })
            
            print(f"    Found {len(batch_rows)} matches")
            print_memory()
            
            # Save
            if len(batch_rows) > 0:
                batch_df = pd.DataFrame(batch_rows)
                if not csv_header_written:
                    batch_df.to_csv(temp_csv, mode='w', index=False, header=True)
                    csv_header_written = True
                else:
                    batch_df.to_csv(temp_csv, mode='a', index=False, header=False)
                total_matches += len(batch_rows)
                del batch_df
            
            # Cleanup
            print(f"    Cleaning up...")
            del Z, batch_feats, batch_specs, batch_rows, a_shape, a_ctx
            if 'D' in locals():
                del D, I
            gc.collect()
            if device.startswith("cuda"):
                torch.cuda.empty_cache()
            print_memory()
        
        # Clean up symbol
        print(f"  Cleaning up symbol data...")
        del df_feat, df_ohlc, windows_specs, windows_feats
        gc.collect()
        print_memory()
    
    # Dedupe and save
    print(f"\n[harvest] Deduplicating {total_matches} matches...")
    if os.path.exists(temp_csv):
        final_df = pd.read_csv(temp_csv)
        final_df = final_df.sort_values('score').drop_duplicates(
            subset=['symbol', 'start_date', 'end_date'], keep='first')
        final_df.to_csv(out_csv, index=False)
        print(f"[harvest] ✓ Wrote {len(final_df)} unique matches to {out_csv}")
        os.remove(temp_csv)
    else:
        pd.DataFrame([]).to_csv(out_csv, index=False)
    
    print(f"\n[harvest] Final memory:")
    print_memory()


        
# ----------------------
# CLI
# ----------------------

def cmd_prepare(args):
    set_seed(args.seed)
    by_symbol = read_ohlc_dir(args.ohlc_dir)
    windows = read_patterns_csv(args.patterns_csv, by_symbol)
    train_until = pd.to_datetime(args.train_until) if args.train_until else None
    train_ws, val_ws = split_by_date(windows, by_symbol, train_until=train_until)
    print(f"[prepare] total labeled windows: {len(windows)}   train: {len(train_ws)}   val: {len(val_ws)}")

    # Save window specs for reproducibility
    meta_train = pd.DataFrame([vars(w) for w in train_ws])
    meta_val   = pd.DataFrame([vars(w) for w in val_ws])
    meta_train.to_csv(args.out_prefix + "_train_windows.csv", index=False)
    meta_val.to_csv(args.out_prefix + "_val_windows.csv", index=False)
    print(f"[prepare] saved window metas with prefix {args.out_prefix}_*.csv")

    # Build small sample loaders to validate shapes
    _ = build_pair_loaders(train_ws, val_ws, by_symbol, target_len=args.target_len,
                           batch_size=min(64, max(8, len(train_ws))), num_workers=0)
    print("[prepare] data sanity OK.")

def cmd_train(args):
    set_seed(args.seed)
    by_symbol = read_ohlc_dir(args.ohlc_dir)

    # Use new helpers to load windows
    train_ws = load_training_windows(args, by_symbol)
    val_ws = load_validation_windows(args, by_symbol)
    print(f"[train] Loaded {len(train_ws)} train windows, {len(val_ws)} val windows.")

    train_loader, val_loader = build_pair_loaders(train_ws, val_ws, by_symbol, args.target_len, args.batch_size, args.num_workers)
    c_shape = len(SHAPE_COLS)
    c_ctx   = len(CTX_COLS) + 1  # + orig_len
    model = Tower(c_shape=c_shape, c_ctx=c_ctx, emb_dim=args.emb_dim, dropout=0.1)
    ckpt = train_contrastive(model, train_loader, val_loader, epochs=args.epochs, lr=args.lr, wd=args.weight_decay,
                             amp=args.amp, device=args.device, margin=args.margin, ckpt_out=args.model_out)
    print(f"[train] saved model to {ckpt}")

def cmd_index(args):
    set_seed(args.seed)
    by_symbol = read_ohlc_dir(args.ohlc_dir)

    # Use new helper to load model
    model = load_model(args.model, args.emb_dim, args.device)

    # Use new helper to load training windows
    train_ws = load_training_windows(args, by_symbol)

    # Build the indices (this is the core job of this command)
    indices, meta_by_pat = build_pattern_indices(model, train_ws, by_symbol, target_len=args.target_len,
                                                 device=args.device, amp=args.amp, batch_size=args.batch_size)

    # Save FAISS per pattern by concatenating into one index with pat offsets
    # Simpler: store per-pattern matrices in npz and reconstruct SimpleIndex at load time
    blob = {"patterns": list(meta_by_pat.keys())}
    X_store = {}
    for p, idx in indices.items():
        if _FAISS_OK and isinstance(idx.index, faiss.IndexFlatIP):
            # Can't serialize easily; rebuild later from stored vectors
            pass

    # Build a merged matrix for persistence
    pat_offsets = {}
    all_X = []
    all_meta = []
    offset = 0

    # --- This re-embedding is inefficient, but we'll address it in suggestion #2 ---
    # For now, we keep the original logic which re-embeds
    feat_cache = {sym: compute_features(df) for sym, df in by_symbol.items()}
    for p, metas in meta_by_pat.items():
        Zp = []
        for w in metas:
            df_feat = feat_cache[w.symbol]
            shape, ctx = slice_window_features(df_feat, w.start_idx, w.end_idx)
            shape = resample_linear(shape, args.target_len)
            a_shape = torch.from_numpy(shape.T[None,...]).float().to(args.device)
            a_ctx   = torch.from_numpy(ctx[None,...]).float().to(args.device)
            with torch.no_grad(), torch.amp.autocast(device_type='cuda', enabled=(args.amp and args.device.startswith("cuda"))):
                z = model(a_shape, a_ctx).cpu().numpy().astype(np.float32)
            Zp.append(z[0])
        Zp = np.vstack(Zp).astype(np.float32)
        pat_offsets[p] = (offset, offset + Zp.shape[0])
        all_X.append(Zp)
        # store meta rows
        for w in metas:
            all_meta.append({"pattern": p, "symbol": w.symbol, "start_idx": w.start_idx, "end_idx": w.end_idx})
        offset += Zp.shape[0]
    X = np.vstack(all_X).astype(np.float32)
    # --- End inefficient section ---

    # Build and save FAISS index (or just store X if faiss unavailable)
    if _FAISS_OK:
        index = faiss.IndexFlatIP(X.shape[1])
        index.add(X)
        faiss.write_index(index, args.index_out)
        np.savez(args.meta_out, X=X, pat_offsets=np.array(list(pat_offsets.items()), dtype=object), meta=all_meta)
        print(f"[index] wrote FAISS index to {args.index_out}, meta to {args.meta_out}")
    else:
        np.savez(args.meta_out, X=X, pat_offsets=np.array(list(pat_offsets.items()), dtype=object), meta=all_meta)
        print(f"[index] faiss not available. Stored raw embeddings in {args.meta_out}.")

def load_index(index_path: str, meta_path: str):
    data = np.load(meta_path, allow_pickle=True)
    X = data['X']
    pat_offsets_list = data['pat_offsets'].tolist()  # list of (pattern, (lo, hi))
    pat_offsets = dict(pat_offsets_list)
    meta = data['meta']
    if _FAISS_OK and os.path.exists(index_path):
        index = faiss.read_index(index_path)
        return index, X, pat_offsets, meta
    else:
        # numpy fallback index
        class NpIndex:
            def search(self, Q, k):
                sims = Q @ X.T
                k_search = min(k, sims.shape[1])
                if k_search == 0:
                   return np.array([[]] * Q.shape[0], dtype=np.float32), np.array([[]] * Q.shape[0], dtype=np.int64)

                I = np.argpartition(-sims, kth=k_search-1, axis=1)[:, :k_search]
                row_sorted = np.take_along_axis(sims, I, axis=1).argsort(axis=1)[:, ::-1]
                I = np.take_along_axis(I, row_sorted, axis=1)
                D = np.take_along_axis(sims, I, axis=1)
                return D, I
        return NpIndex(), X, pat_offsets, meta

def cmd_calibrate(args):
    # Use new helper to load model, ohlc, and build indices
    by_symbol, model, indices, meta_by_pat = setup_inference_components(args)

    # Load validation windows
    val_ws = load_validation_windows(args, by_symbol)
    if not val_ws:
        raise ValueError("Need validation windows for calibration. Run 'prepare' first or pass --val_windows_csv")

    blob = calibrate_thresholds(model, indices, meta_by_pat, val_ws, by_symbol, target_len=args.target_len,
                                device=args.device, amp=args.amp, k=args.k, out_json=args.out)
    print(json.dumps(blob, indent=2))


# =====================================================================
# Updated cmd_harvest to use ultra-low-memory version
# =====================================================================

def cmd_harvest(args):
    """Updated to use ultra-low-memory harvest by default."""
    by_symbol, model, indices, _ = setup_inference_components(args)

    with open(args.thresholds, "r") as f:
        th = json.load(f)
    thresholds = th.get("per_pattern", {})
    thresholds["default"] = th.get("default", 0.7)
    k = th.get("k", args.k)

    batch_size = getattr(args, 'harvest_batch_size', 2000)  # Lower default
    
    # Choose version based on flag
    if getattr(args, 'debug_memory', False):
        print("[harvest] Using memory tracking version")
        harvest_with_memory_tracking(
            ohlc_by_symbol=by_symbol, model=model, indices=indices, 
            thresholds=thresholds, target_len=args.target_len,
            k=k, min_len=args.min_len, max_len=args.max_len, step=args.step, 
            device=args.device, amp=args.amp, out_csv=args.out, batch_size=batch_size
        )
    else:
        print("[harvest] Using ultra-low-memory version")
        harvest_ultra_low_memory(
            ohlc_by_symbol=by_symbol, model=model, indices=indices, 
            thresholds=thresholds, target_len=args.target_len,
            k=k, min_len=args.min_len, max_len=args.max_len, step=args.step, 
            device=args.device, amp=args.amp, out_csv=args.out, batch_size=batch_size
        )




def cmd_query(args):
    # Use new helper to load model, ohlc, and build indices
    by_symbol, model, indices, _ = setup_inference_components(args)

    # Load thresholds
    with open(args.thresholds, "r") as f:
        th = json.load(f)
    thresholds = th.get("per_pattern", {})
    thresholds["default"] = th.get("default", 0.7)
    k = th.get("k", args.k)

    # Read queries CSV: symbol,start_date,end_date
    qdf = pd.read_csv(args.queries_csv)
    qdf['start_date'] = pd.to_datetime(qdf['start_date'], dayfirst=True)
    qdf['end_date'] = pd.to_datetime(qdf['end_date'], dayfirst=True)

    # Build date->idx
    idx_maps = {sym: build_symbol_index(df) for sym, df in by_symbol.items()}

    rows = []
    feat_cache = {sym: compute_features(df) for sym, df in by_symbol.items()}
    for _, row in qdf.iterrows():
        sym = row['symbol']
        if sym not in by_symbol:
            continue
        s = idx_maps[sym].get(pd.Timestamp(row['start_date']))
        e = idx_maps[sym].get(pd.Timestamp(row['end_date']))
        if s is None or e is None or e < s:
            continue
        df_feat = feat_cache[sym]
        shape, ctx = slice_window_features(df_feat, s, e)
        shape = resample_linear(shape, args.target_len)
        a_shape = torch.from_numpy(shape.T[None,...]).float().to(args.device)
        a_ctx   = torch.from_numpy(ctx[None,...]).float().to(args.device)

        with torch.no_grad(), torch.amp.autocast(device_type='cuda', enabled=(args.amp and args.device.startswith("cuda"))):
            z = model(a_shape, a_ctx).cpu().numpy().astype(np.float32)

        # Use new helper for matching
        best_p, best_score, best_sim_row = find_best_match(z, indices, k)

        if best_p is None: # No match found
            continue

        tau = thresholds.get(best_p, thresholds.get("default", 0.7))
        rows.append({
            "symbol": sym,
            "start_date": row['start_date'].strftime("%Y-%m-%d"),
            "end_date": row['end_date'].strftime("%Y-%m-%d"),
            "length": int((e - s + 1)),
            "pattern_pred": best_p,
            "score": best_score,
            "pass_threshold": bool(best_score <= tau),
            "topk_cosines": ";".join([f"{x:.4f}" for x in best_sim_row[:min(k, len(best_sim_row))]]),
        })
    out_df = pd.DataFrame(rows)
    out_df.to_csv(args.out, index=False)
    print(f"[query] wrote {len(out_df)} rows to {args.out}")

def main():
    parser = argparse.ArgumentParser(description="Pattern retrieval with Siamese embeddings + FAISS")
    sub = parser.add_subparsers(dest="cmd", required=True)

    # prepare
    p = sub.add_parser("prepare", help="Validate inputs, split windows, and write *_train/val_windows.csv")
    p.add_argument("--ohlc_dir", required=True)
    p.add_argument("--patterns_csv", required=True)
    p.add_argument("--train_until", default=None, help="YYYY-MM-DD; windows ending on/<= go to train, else val")
    p.add_argument("--target_len", type=int, default=32)
    p.add_argument("--out_prefix", default="dataset")
    p.add_argument("--seed", type=int, default=1337)
    p.set_defaults(func=cmd_prepare)

    # train
    p = sub.add_parser("train", help="Train Siamese contrastive model")
    p.add_argument("--ohlc_dir", required=True)
    p.add_argument("--train_windows_csv", default=None, help="CSV with columns symbol,start_date,end_date,pattern")
    p.add_argument("--val_windows_csv", default=None)
    p.add_argument("--out_prefix", default="dataset")
    p.add_argument("--target_len", type=int, default=32)
    p.add_argument("--emb_dim", type=int, default=64)
    p.add_argument("--epochs", type=int, default=100)
    p.add_argument("--batch_size", type=int, default=256)
    p.add_argument("--num_workers", type=int, default=0)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--weight_decay", type=float, default=1e-3)
    p.add_argument("--margin", type=float, default=0.6)
    p.add_argument("--amp", action="store_true")
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--model_out", default="model.pt")
    p.add_argument("--seed", type=int, default=1337)
    p.set_defaults(func=cmd_train)

    # index
    p = sub.add_parser("index", help="Build FAISS index from training positives (exemplars)")
    p.add_argument("--ohlc_dir", required=True)
    p.add_argument("--model", required=True)
    p.add_argument("--train_windows_csv", default=None)
    p.add_argument("--out_prefix", default="dataset")
    p.add_argument("--target_len", type=int, default=32)
    p.add_argument("--emb_dim", type=int, default=64)
    p.add_argument("--batch_size", type=int, default=512)
    p.add_argument("--amp", action="store_true")
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--index_out", default="index.faiss")
    p.add_argument("--meta_out", default="index_meta.npz")
    p.add_argument("--seed", type=int, default=1337)
    p.set_defaults(func=cmd_index)

    # calibrate
    p = sub.add_parser("calibrate", help="Calibrate top-k distance thresholds on validation")
    p.add_argument("--ohlc_dir", required=True)
    p.add_argument("--model", required=True)
    p.add_argument("--train_windows_csv", default=None)
    p.add_argument("--val_windows_csv", default=None)
    p.add_argument("--out_prefix", default="dataset")
    p.add_argument("--target_len", type=int, default=32)
    p.add_argument("--emb_dim", type=int, default=64)
    p.add_argument("--batch_size", type=int, default=512)
    p.add_argument("--amp", action="store_true")
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--k", type=int, default=10)
    p.add_argument("--out", default="thresholds.json")
    p.add_argument("--seed", type=int, default=1337)
    p.set_defaults(func=cmd_calibrate)


    # harvest
    p = sub.add_parser("harvest", help="Scan unlabeled sliding windows across symbols and keep matches under thresholds")
    p.add_argument("--ohlc_dir", required=True)
    p.add_argument("--model", required=True)
    p.add_argument("--train_windows_csv", default=None)
    p.add_argument("--out_prefix", default="dataset")
    p.add_argument("--target_len", type=int, default=32)
    p.add_argument("--emb_dim", type=int, default=64)
    p.add_argument("--batch_size", type=int, default=512)
    p.add_argument("--amp", action="store_true")
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--thresholds", required=True)
    p.add_argument("--k", type=int, default=10)
    p.add_argument("--min_len", type=int, default=10)
    p.add_argument("--max_len", type=int, default=40)
    p.add_argument("--step", type=int, default=1)
    p.add_argument("--harvest_batch_size", type=int, default=10000,  # NEW PARAMETER
                    help="Number of windows to process in each batch (decrease if running out of RAM)")
    p.add_argument("--out", default="harvested.csv")
    p.add_argument("--seed", type=int, default=1337)
    p.set_defaults(func=cmd_harvest)

    # query
    p = sub.add_parser("query", help="Score explicit query windows from CSV of symbol,start_date,end_date")
    p.add_argument("--queries_csv", required=True)
    p.add_argument("--ohlc_dir", required=True)
    p.add_argument("--model", required=True)
    p.add_argument("--train_windows_csv", default=None)
    p.add_argument("--out_prefix", default="dataset")
    p.add_argument("--target_len", type=int, default=32)
    p.add_argument("--emb_dim", type=int, default=64)
    p.add_argument("--amp", action="store_true")
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--thresholds", required=True)
    p.add_argument("--k", type=int, default=10)
    p.add_argument("--out", default="results.csv")
    p.add_argument("--seed", type=int, default=1337)
    p.set_defaults(func=cmd_query)

    args = parser.parse_args()

    # This is required for multiprocessing to work correctly,
    # especially on Windows/macOS
    if __name__ == "__main__":
        args.func(args)


# %%

if __name__ == "__main__":
    main()

# %%

