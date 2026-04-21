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
- Add dependencies outside `pyproject.toml`.
- Modify the evaluation harness. The `evaluate_fmeasure` function is ground truth.

**The Goal:**
Get the lowest `val_bpb`. 
*Note:* The framework prints `val_bpb:` but inside `train.py` this is mathematically evaluating `1.0 - F_measure`. So minimizing `val_bpb` maximizes the F_measure (IoU/Precision/Recall metric for the text masks).
Your task is to reach the best text semantic segmentation accuracy.

Since time budget is fixed, consider:
- Mongolian text is typically vertical and very long. Asymmetric convolutions `(N x 1)` or `(1 x N)` might be much faster and better than `(3 x 3)`.
- The dataset has noisy background. Attention mechanisms might help.
- Do not let VRAM blow up dramatically.

**Simplicity criterion**: 
Keep the model elegant. Deleting complex code for the same F-measure is a huge win.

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
