# autoresearch Text Detection Optimization

This is an experiment to have the LLM do its own research for Computer Vision, specifically optimizing a Neural Network for Mongolian-Chinese bimodal text detection.

## Setup

To set up a new experiment, work with the user to:

1. **Agree on a run tag**: propose a tag based on today's date (e.g. `apr21`). The branch `autoresearch/<tag>` must not already exist — this is a fresh run.
2. **Create the branch**: `git checkout -b autoresearch/<tag>` from current master.
3. **Read the in-scope files**: Read these files for full context:
   - `README.md`
   - `prepare.py` — fixed constants, generated synthetic MSRA-TD500-like text data, dataloader, F-measure evaluation. Do not modify.
   - `train.py` — the file you modify. Baseline is a SimpleFPNTextDetector.
4. **Verify data exists**: Check that `~/.cache/autoresearch/data_cv` contains images. If not, run `uv run prepare.py`.
5. **Initialize results.tsv**.
6. **Confirm and go**.

## Experimentation

Each experiment runs on a single GPU for a **fixed time budget of 5 minutes**. Launch using: `uv run train.py`.

**What you CAN do:**
- Modify `train.py`. Architecture, FPN layers, backbone depth, loss scaling (e.g. adding OHEM or focal loss instead of plain BCE), optimizer, LR scheduler, augmentation inside the loop -> ALL fair game.

**What you CANNOT do:**
- Modify `prepare.py`. It is read-only.

Your task is to optimize a PyTorch End-to-End OCR model specifically for TRADITIONAL VERTICAL MONGOLIAN ARCHIVES.

### Goal
Minimize the `val_bpb` (which is evaluated as `1.0 - F_Measure + 1.0 - Word_Accuracy`).
This forces you to maximize both the detection precision/recall and the sequence recognition exact match rate.

### Domain Specific Guidelines
The dataset contains **vertically stacked, connected characters** (top-to-bottom) on noisy degraded backgrounds. 
1. **Vertical Feature Extraction**: The baseline extracts `(32, 8)` vertical RoIs and uses the Height `H` as the sequence axis for the RNN. Do not accidentally flip this to `W` unless you are changing the underlying architecture to use rotated images!
2. **Deformable & Asymmetric Convolutions**: Traditional Mongolian has extreme aspect ratios (long and thin). Explore `1x7` or `7x1` convolutions, or insert Deformable Convolutions (if computationally feasible) to capture the long strokes.
3. **Spatial Transformer Networks (STN)**: Consider inserting an STN before the `roi_pool` to rectify curved vertical archive lines.
4. **Attention Mechanisms**: You are encouraged to insert `Triplet Attention` or `Bi-Track Attention` to balance height-channel dependencies before the sequence decoder.
5. **Time Budget**: You ONLY have 300 seconds per generation. If you introduce a heavy Transformer, you MUST aggressively downsample beforehand, otherwise you will hit the time limit and fail.

## The experiment loop

LOOP FOREVER:
1. Tune `train.py`
2. `git commit`
3. `uv run train.py > run.log 2>&1`
4. `grep "^val_bpb:\|^peak_vram_mb:" run.log`
5. If crash, `tail -n 50 run.log` to fix.
6. Record results to `results.tsv` (untracked).
7. If val_bpb improved (lower), advance Branch. Else revert.
8. NEVER STOP until interrupted by human.
