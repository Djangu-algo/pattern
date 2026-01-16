# Pattern Embedder (Siamese 1D-CNN + FAISS)

This is a complete, minimal pipeline to find *similar* OHLC candlestick windows across many stocks without using images.

## What it does
- Extracts **shape** features per bar (body, upper wick, lower wick, return) and **context** scalars (HL range %, ATR %, orig length).
- Z-normalizes shape **within each window** (amplitude-invariant), keeps context as-is (so magnitude can still matter).
- Resamples variable-length windows (10–40 bars) to a fixed **32** time bins for the CNN.
- Trains a **Siamese 1D-CNN** with **contrastive loss** (positives from augmentations; negatives from other patterns).
- Builds a **FAISS** index of your positive exemplars.
- **Calibrates a top-k distance threshold** on validation.
- **Harvests** similar windows from unlabeled data (across all symbols).

## Install
```bash
pip install numpy pandas torch --extra-index-url https://download.pytorch.org/whl/cu124  # or your CUDA/CPU wheel
pip install faiss-cpu  # or faiss-gpu
```

## Data formats

### OHLC files
One CSV per symbol in a directory, e.g. `data/ohlc/AAPL.csv` with columns:
```
Date,Open,High,Low,Close[,Volume]
2023-01-03,130.26,130.90,124.17,125.07,................
...
```

### Labeled patterns (training/validation)
`patterns.csv` with columns:
```
symbol,start_date,end_date,pattern
AAPL,2023-02-01,2023-02-20,bull_flag
MSFT,2022-11-03,2022-11-18,bull_flag
SPY,2021-05-10,2021-05-28,bear_abcd
...
```
- Dates are **inclusive**; they must exist in the symbol's OHLC file.

## Typical workflow

1) **Prepare** (split into train/val by end-date)
```bash
python pattern_embedder.py prepare \
  --ohlc_dir data/ohlc \
  --patterns_csv data/patterns.csv \
  --train_until 2024-12-31 \
  --target_len 32 \
  --out_prefix dataset
```

2) **Train** the Siamese model (contrastive)
```bash
python pattern_embedder.py train \
  --ohlc_dir data/ohlc \
  --out_prefix dataset \
  --epochs 80 --batch_size 256 --amp \
  --model_out model.pt
```

3) **Index** your training exemplars (per-pattern) into FAISS
```bash
python pattern_embedder.py index \
  --ohlc_dir data/ohlc \
  --model model.pt \
  --out_prefix dataset \
  --index_out index.faiss --meta_out index_meta.npz
```

4) **Calibrate** thresholds on validation windows
```bash
python pattern_embedder.py calibrate \
  --ohlc_dir data/ohlc \
  --model model.pt \
  --out_prefix dataset \
  --k 10 \
  --out thresholds.json
```

5) **Harvest** from unlabeled windows across all symbols
```bash
python pattern_embedder.py harvest \
  --ohlc_dir data/ohlc \
  --model model.pt \
  --out_prefix dataset \
  --thresholds thresholds.json \
  --k 10 --min_len 10 --max_len 40 --step 1 \
  --out harvested.csv
```

6) **Query** explicit windows
Prepare `queries.csv`:
```
symbol,start_date,end_date
AAPL,2024-03-01,2024-03-20
MSFT,2023-05-15,2023-06-05
```
Run:
```bash
python pattern_embedder.py query \
  --queries_csv data/queries.csv \
  --ohlc_dir data/ohlc \
  --model model.pt \
  --out_prefix dataset \
  --thresholds thresholds.json \
  --k 10 \
  --out results.csv
```

## Notes
- Uses **cosine similarity** on **L2-normalized** embeddings. Score = avg(1 - top-k cosine) → lower is better.
- Augmentations applied to positives: jitter, amplitude scaling, small time masks, light time-warp.
- If FAISS is not installed, the script falls back to a numpy brute-force nearest neighbor (OK for small data).
- GPU training: add `--amp` and ensure `--device cuda` (default when CUDA is available).
- You can change `SHAPE_COLS` and `CTX_COLS` in the script to add/remove features.
- For more robust negatives, add near-miss mining after the first harvest pass.

Good luck and happy pattern hunting!
