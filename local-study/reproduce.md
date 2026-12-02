# Reproduce the Apple Silicon study

This Apple Silicon experiment compares the 2B base model with the adapter selected at epoch 1. Complete [setup](../README.md#set-up) and run the commands from the project root. Replaying the original run requires the team handoff, which contains the selected adapter, its training receipts, held-out run records and freeze files.

## Prepare the benchmark

```bash
export PYTHONPATH=.:code:local-study
work=$(mktemp -d)
assets=data/assets
study=data/study
prepared="$work/prepared"
python -m meme_study.reference_cli prepare \
  --metadata "$assets/candidates/raw/memebench-metadata.jsonl" \
  --selection "$study/selection.json" --hints "$study/hints.json" \
  --pairs "$study/pairs.json" --config "$study/config.json" \
  --data-root "$assets" --output "$prepared"
python -m meme_study.reference_cli inspect --prepared "$prepared" --data-root "$assets"
```

The original plan references 105 images. Check that the prepared SHA-256 is `e50d1e56349da4021dee6e88b82d38e7bb5d7194ac397c4b5be2f9d44846a4f5`.

## Replay the recorded scoring

Run these commands from the handoff containing the saved judge outputs and scoring freezes.

```bash
python local-study/explanation_score_fences.py \
  --prepared "$prepared" --runs results/explanations/runs \
  --freeze-receipt local-study/explanation-runs.freeze.json \
  --scoring-freeze local-study/explanation-scoring.freeze.json \
  score --split test --output "$work/a-replayed"
python local-study/verify_results.py --results results
```

Task A first scores the saved judge responses as written. Its supplementary score strips a single enclosing JSON fence. Task B checks the exact cue and relation on each variant, then combines the three variant scores. The [protocol](protocol.md) defines the denominators and adapter selection rule.

## Rerun training and generation

On Apple Silicon, create a separate Python 3.12 environment and restore the pinned checkpoints by SHA-256. Keep the selected adapter from the handoff for replaying the original evaluation.

```bash
run=training/runs/mlx-qwen3vl-2b
python3.12 -m venv .venv-mlx
source .venv-mlx/bin/activate
python -m pip install -r "$run/requirements-resolved.txt"
python local-study/models/restore.py base --download
# Restore the independent judge for Task A.
python local-study/models/restore.py judge --download
export HF_HUB_OFFLINE=1
```

For a new training run, work in a fresh copy of the handoff. Move `$run/full/` and `local-study/training/epoch-02/` aside and keep their original receipts. Run `python "$run/local_train.py" full`, then `python local-study/training/continue_lora.py 2`. Both epochs use the same 98 training examples and 33 validation examples.

The handoff has the verified model inputs at `$run/data`. To rebuild them, use a separate copy. Run `export_mlx.py --training-root training --output "$work/mlx-data" --eval-root .`, then run `cap_image_pixels.py "$work/mlx-data"` once.

For Task A, run `local-study/explanation_study.py` on the development split for `base` and `lora`. Then run `local-study/explanation_batch_judge.py` with `--batch-size 6`. Freeze the new judge and scoring settings before generating held-out outputs.

For Task B, run `pair_study.py` (free decoding) and `pair_constrained_study.py` (constrained decoding) from the same directory. Use their `freeze` commands before each fresh held-out run. CLI help lists the model, adapter, dataset, freeze and output flags. Keep each run's outputs together with its own receipts.
