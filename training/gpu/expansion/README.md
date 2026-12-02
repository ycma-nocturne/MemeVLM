# Expanded 4B experiments

Compare the pinned Qwen3-VL-4B base with two LoRA profiles trained with seeds 42, 43, and 44. The Chinese profile repeats its 98 distinct rows until it matches the bilingual profile's 770 rows per epoch. Both profiles use 291 optimizer updates and the same 193 validation rows. Select the checkpoint with the lowest validation loss at steps 97, 194, and 291.

## Stage the workspace

Create a fresh experiment directory (`ROOT`) with the `MemeVLM` checkout or extracted project inside it, renamed to `project`. Put the data-preparation environment on `PATH` and [restore the images](../README.md#export-training-data). Download the three pinned SemEval archives and `memeqa-test.json` into `ROOT/sources` as described in the [MemeQA preparation guide](../eval/memeqa/README.md#prepare-the-inputs). Run the following commands from `ROOT` to stage the pilot records and build the inputs.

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

The MemeQA manifest covers 1,027 questions on 166 images. The primary subset contains 816 questions on 134 images. The release includes the original base and seed-42 bilingual prediction ledgers, the checkpoint selection receipt, and the evaluation freeze. To train the bilingual seed-42 adapter yourself, run `training/gpu/launch.py train` from the [base training guide](../README.md) with a separate output directory.

## Train and evaluate

Use the [4B CUDA environment](../README.md#prepare-a-gpu-host) and place the pinned Qwen snapshot at `ROOT/model`. Train each of the five remaining `(PROFILE, SEED)` combinations on one allocated GPU.

| Profile | Seeds | Training arm | Dataset |
|---|---|---|---|
| `bilingual` | 43, 44 | `ARM=bilingual` | `DATASET="$ROOT/inputs/sft-bilingual"` |
| `chinese` | 42, 43, 44 | `ARM=chinese-replay` | `DATASET="$exp/inputs/chinese-control"` |

```sh
run="$exp/train-runs/$PROFILE-$SEED"
python "$exp/matched_controls.py" --project "$REPO" train \
  --arm "$ARM" --seed "$SEED" --dataset "$DATASET" --model "$ROOT/model" --output "$run"
```

For each new adapter, use the [paired English evaluator](../eval/README.md) to freeze its inputs and run the adapter. Write freeze.json and runs/ under final-expansion/synthetic-runs/PROFILE-SEED. The aggregator checks the archived base and bilingual seed-42 ledgers before it reuses their predictions.

Run the MemeQA evaluator once per new adapter. Once all seven arms have finished, run the aggregation command once.

~~~sh
python -B "$exp/run_native.py" --root "$ROOT" --arm "$PROFILE-$SEED"
python -B "$exp/aggregate.py" --root "$ROOT"
~~~

The aggregate reports accuracy on all eligible MemeQA questions and on the primary subset, which excludes the original pilot images. To check the paper's main effects from the published per-question rows, run `python result-replay/replay.py` from the project root.

