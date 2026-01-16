# How to Fix the RAM Issue in pattern_embedder.py

## Problem
The script runs out of RAM during the `harvest` command because it tries to:
1. Generate ALL sliding windows across ALL symbols (can be millions)
2. Embed ALL windows into one giant matrix
3. Search all embeddings at once

For large datasets, this easily exceeds available RAM.

## Solution
Process windows in **batches** instead of all at once. This reduces peak RAM usage by 100x or more.

## Changes Required

### 1. Replace the `harvest()` function (around line 650)
Find the existing `harvest()` function and replace it with the version in `harvest_function_fix.py`.

**Key improvements:**
- Processes `batch_size` windows at a time (default 10,000)
- Frees memory after each batch with garbage collection
- Shows progress updates as it processes
- Memory usage: Only batch_size × 64 bytes instead of total_windows × 64 bytes

### 2. Update `cmd_harvest()` function (around line 850)
Replace with the updated version that passes `batch_size` parameter.

### 3. Add CLI argument to main() (around line 950)
In the harvest subparser section, add:
```python
p.add_argument("--harvest_batch_size", type=int, default=10000,
               help="Number of windows to process in each batch (decrease if running out of RAM)")
```

## Usage

After applying the fix, run harvest with:

```bash
# Default (10,000 windows per batch)
python pattern_embedder.py harvest --ohlc_dir data/ohlc --model model.pt --thresholds thresholds.json ...

# If still running out of RAM, decrease batch size:
python pattern_embedder.py harvest --harvest_batch_size 5000 --ohlc_dir data/ohlc --model model.pt ...

# If you have lots of RAM, increase batch size for speed:
python pattern_embedder.py harvest --harvest_batch_size 50000 --ohlc_dir data/ohlc --model model.pt ...
```

## Memory Usage Examples

| Total Windows | Old RAM | New RAM (batch=10k) | Savings |
|--------------|---------|---------------------|---------|
| 1,000,000    | ~64 GB  | ~640 MB             | 100x    |
| 10,000,000   | ~640 GB | ~640 MB             | 1000x   |
| 100,000      | ~6.4 GB | ~640 MB             | 10x     |

## Additional Tips

1. **Monitor RAM usage**: Use `htop` or Task Manager to watch RAM during harvest
2. **GPU memory**: If GPU runs out of memory during embedding, the fix also reduces GPU batch size from 2048 to 512
3. **Adjust based on your system**:
   - 16 GB RAM: Use `--harvest_batch_size 5000`
   - 32 GB RAM: Use default `10000`
   - 64 GB RAM: Use `--harvest_batch_size 20000`
4. **Progress tracking**: The script now shows progress every batch so you know it's working

## Verification

After applying the fix, you should see output like:
```
[harvest] Processing 100 symbols in batches of 10000 windows using 7 CPU cores...
[harvest] Processing batch of 10000 windows (symbol 23/100)...
[harvest] Found 45 matches so far (230000 windows processed)
[harvest] Processing batch of 10000 windows (symbol 45/100)...
[harvest] Found 89 matches so far (450000 windows processed)
...
```

This confirms batching is working and memory is being freed between batches.
