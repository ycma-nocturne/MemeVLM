# Expanded 4B experiments

The experiment compares the pinned Qwen3-VL-4B base with two LoRA profiles across seeds 42, 43, and 44. The Chinese profile repeats 98 unique rows to match the bilingual profile's 770 rows per epoch. Both profiles use 291 optimizer updates and the same 193 validation rows. Checkpoint selection uses validation loss at steps 97, 194, and 291.

## Stage the workspace

Start with a fresh experiment directory (`ROOT`) containing the extracted `MemeVLM` folder renamed to `project`. Put the data-preparation environment on `PATH` and restore the images using the [three restoration commands](../README.md#export-training-data). Place the three SemEval archives and `memeqa-test.json` under `ROOT/sources` following the [pinned downloads](../eval/memeqa/README.md#prepare-the-inputs). The following commands start in `ROOT` and use the supplied pilot records:

```sh
ROOT="$PWD"
REPO="$ROOT/project"
exp="$ROOT/final-expansion"
records="$REPO/training/gpu/expansion/records"
mkdir -p "$exp/inputs" "$ROOT/inputs" "$ROOT/output" "$ROOT/sources"
cp "$REPO/training/gpu/expansion/"*.py "$exp/"
cp "$REPO/training/gpu/eval/memeqa/run_memeqa.py" "$exp/"
cp "$REPO/training/gpu/eval/memeqa/prepare.py" "$exp/pilot_prepare.py"
cp "$records/pilot-manifest.json" "$ROOT/sources/"
cp "$records/protocol.json" "$exp/"
cp -R "$records/evaluation" "$ROOT/evaluation"
ln -s "$REPO/training/bilingual" "$ROOT/evaluation/english-corpus"
cp -R "$records/bilingual-42" "$ROOT/output/bilingual"
cp -R "$records/native-runs" "$exp/native-runs"
(cd "$ROOT/sources" && python "$exp/build_expanded.py" --project "$REPO" --output "$exp/native")
python "$REPO/training/gpu/prepare_data.py" export --project "$REPO" \
  --profile bilingual --output "$ROOT/inputs/sft-bilingual"
python "$REPO/training/gpu/prepare_data.py" export --project "$REPO" \
  --profile chinese --output "$exp/inputs/chinese-source"
python "$exp/matched_controls.py" --project "$REPO" prepare \
  --bilingual "$ROOT/inputs/sft-bilingual" --chinese "$exp/inputs/chinese-source" \
  --output "$exp/inputs/chinese-control"
```

The native manifest contains 1,027 questions on 166 images, including 816 primary questions on 134 images. The original Qwen base and seed-42 mixed ledgers, selection receipt and freeze are bundled. Independently refitting seed 42 uses `training/gpu/launch.py train` in the [base training guide](../README.md), writing a new run in a separate directory.

## Train and evaluate

Use the [4B CUDA environment](../README.md#prepare-a-gpu-host) and its pinned Qwen snapshot at `ROOT/model`. For the five remaining arms, run each `(PROFILE, SEED)` on one allocated GPU: `bilingual` for 43/44 and `chinese` for 42/43/44. For bilingual set `ARM=bilingual` and `DATASET="$ROOT/inputs/sft-bilingual"`; for Chinese set `ARM=chinese-replay` and `DATASET="$exp/inputs/chinese-control"`.

```sh
run="$exp/train-runs/$PROFILE-$SEED"
python "$exp/matched_controls.py" --project "$REPO" train \
  --arm "$ARM" --seed "$SEED" --dataset "$DATASET" --model "$ROOT/model" --output "$run"
```

For each new adapter, use the [paired English evaluator](../eval/README.md) to freeze and run the adapter arm. Write freeze.json and runs/ under final-expansion/synthetic-runs/PROFILE-SEED. The aggregate verifies the original base and bilingual seed-42 ledgers before reusing them.

Use the expanded runner for each newly trained arm. Then run the aggregator with all seven arms present.

~~~sh
python -B "$exp/run_native.py" --root "$ROOT" --arm "$PROFILE-$SEED"
python -B "$exp/aggregate.py" --root "$ROOT"
~~~

The final aggregation runs once after all arms complete. It reports all eligible native questions and the primary subset outside the original pilot images. The main reported effects can also be checked directly with `python result-replay/replay.py` from the extracted code, using the published per-question rows.

