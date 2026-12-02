# MemeQA follow-up

Does replacing authored examples with MemeQA questions improve test accuracy at the same training budget? Both recipes use 770 records per epoch, including the same 98 Chinese examples, and share 193 training-validation records. The real-meme recipe replaces 64 complete authored families with 256 four-option questions, each on a different image from the official MemeQA None− training split. We use a separate 96-question development set to choose checkpoints and the peak learning rate.

[Run the paired image controls](visual/README.md) · [Reproduce the three headline comparisons](../../../result-replay/README.md)

## Results

| Comparison | Cohort | Three-seed mean accuracy | Paired difference |
| --- | --- | --- | --- |
| Real-meme recipe vs original recipe, both at `1e-4` | Official test, 816 questions on 134 images | 72.47% vs 55.15% | +17.32 pp [14.66, 20.07] |
| Effective batch 4 vs 8 at rank 8 | Confirmation, 433 questions on 77 images | 80.68% vs 78.29% | +2.39 pp [0.61, 4.26] |
| Rank 16 vs 8 at effective batch 4 | Same confirmation cohort | 82.06% vs 80.68% | +1.39 pp [−0.23, 3.15] |

We drew the confirmation cohort from previously unused images in the official MemeQA development split and checked for overlap with training, checkpoint development and earlier test images. Each 95% interval uses 10,000 paired bootstrap draws over images and conditions on the three fitted seeds. The first row measures the combined effect of changing the image source and the supervision format.

At `1e-4`, mean development accuracy rose from 56.25% with the original recipe to 77.43% with the real-meme recipe. The real-meme recipe scored 71.18% at `5e-5`. On the original test cohort, we changed one setting at a time from batch 8, rank 8 and scale 2. Batch 4 gained 3.72 pp, rank 4 lost 2.49 pp, rank 16 gained 2.33 pp and scale 1 lost 3.02 pp. The ablation results include Bonferroni-adjusted intervals.

We kept the real-meme recipe with peak LR `1e-4`, effective batch size 4, LoRA rank 8 and alpha 16. Batch 4 improved confirmation accuracy at all three seeds. Raising the rank to 16 doubled the adapter to 33,030,144 parameters, and the paired interval for the accuracy gain included zero.

[Development scores](results/development.json) · [Paired data comparison](results/data-test.json) · [One-factor ablations](results/ablation.json) · [Configuration confirmation](results/confirmation.json)

## Prepare inputs

Use Python 3.12, Pillow 13.0.0 and NumPy 2.5.4 for data preparation. Follow [Stage the workspace](../expansion/README.md#stage-the-workspace) until you have created `final-expansion/native`. This step populates `$ROOT/project`, `$ROOT/evaluation/freeze.json` and `$ROOT/final-expansion/protocol.json`. The commands below copy the training, ablation and confirmation scripts to a writable directory and download the official training and development annotations.

```sh
WORK="$ROOT/followup"
src="$ROOT/project/training/gpu/followup"
mkdir -p "$WORK" "$WORK/ablations" "$WORK/confirmation"
cp "$src/"*.py "$src/"*.sbatch "$WORK/"
for part in ablations confirmation; do
  cp "$src/$part/"*.py "$src/$part/"*.sh "$src/$part/"*.sbatch "$WORK/$part/"
done
ANNOTATIONS="$ROOT/sources"
ARCHIVES="$ROOT/sources"
rev=e48b332a02f7b25e08459dd7dcf69f19b430c621
for split in train dev; do
  curl -fLsS --retry 2 "https://raw.githubusercontent.com/npnkhoi/memeqa/$rev/data/none_minus/$split.json" \
    -o "$ANNOTATIONS/memeqa-$split.json"
done
```

Build the matched training sets, then prepare the confirmation cohort. The scripts verify both annotation sources and keep the original wording of each question and option.

```sh
python -B "$WORK/prepare_data.py" --project "$ROOT/project" \
  --annotations "$ANNOTATIONS" --memeqa-test "$ANNOTATIONS/memeqa-test.json" \
  --archives "$ARCHIVES" --output "$WORK/prepared"
python -B "$WORK/confirmation/prepare_holdout.py" --project "$ROOT/project" \
  --dev "$ANNOTATIONS/memeqa-dev.json" --prior "$WORK/prepared" \
  --memeqa-test "$ANNOTATIONS/memeqa-test.json" --archives "$ARCHIVES" \
  --output "$WORK/confirmation/prepared"
```

Keep the generated images, answer keys and per-question response ledgers in your research workspace. [MemeQA source revision](https://github.com/npnkhoi/memeqa/tree/e48b332a02f7b25e08459dd7dcf69f19b430c621/data/none_minus) · [SemEval usage terms](https://github.com/di-dimitrov/SEMEVAL-2021-task6-corpus#licensing)

## Train and evaluate

The Slurm script `bootstrap.sbatch` can provision both dependencies under `$ROOT`. It places the pinned Qwen3-VL-4B-Instruct snapshot at `$ROOT/model` and the [CUDA environment](../README.md) at `$ROOT/.venv-cuda`. Set the account and partition for your cluster. Create the log directories before submitting the bootstrap job.

```sh
mkdir -p "$WORK/logs" "$WORK/ablations/logs" "$WORK/confirmation/logs"
sbatch --output="$WORK/logs/bootstrap-%j.log" "$WORK/bootstrap.sbatch" "$ROOT" "$WORK"
```

Wait for each job to finish successfully before submitting the next. Each example requests three tasks on one node with one GPU per task. Adjust the resource request for your cluster.

```sh
sbatch --nodes=1 --ntasks=3 --cpus-per-task=4 --mem=120G --gres=gpu:3 --time=01:30:00 \
  --output="$WORK/logs/data-%j.log" "$WORK/packed.sbatch" "$ROOT" "$WORK" 3
sbatch --nodes=1 --ntasks=3 --cpus-per-task=4 --mem=120G --gres=gpu:3 --time=01:30:00 \
  --output="$WORK/logs/ablation-%j.log" "$WORK/ablations/run.sbatch" "$ROOT" "$WORK" 3
sbatch --nodes=1 --ntasks=3 --cpus-per-task=4 --mem=120G --gres=gpu:3 --time=01:30:00 \
  --output="$WORK/logs/confirmation-%j.log" "$WORK/confirmation/run.sbatch" "$ROOT" "$WORK" select-current
```

Each training run uses one epoch of 770 examples. The two arms share seeds 42, 43 and 44. With effective batch 8, evaluate steps 25, 50, 75 and 97 of the 291-step schedule. Batch 4 fits more updates into the same epoch. Evaluate steps 50, 100, 150 and 193 of its 579-step schedule.

Select the checkpoint with the highest development accuracy and take the earlier step on a tie. A learning-rate tie retains `1e-4`. For confirmation, `select-current` reads the new development predictions and selection records. Use `select` with the archived records to replay the original selection. Confirmation reuses the selected rank-8 checkpoints. The primary training job writes its per-question predictions to `$WORK/results/compact-results.json.gz`.

## Score saved predictions

After a GPU run, score the new test predictions against the native test labels.

```sh
python -B "$WORK/score.py" --runs "$WORK/test-runs" --frozen "$ROOT/final-expansion" \
  --selection "$WORK/selection.json" --output "$WORK/recomputed-data.json"
```

For a CPU replay of the published ablations and confirmation experiment, finish the input preparation above and use the archived predictions below. To score your own GPU run, set `bundles="$WORK"`. Give each command a new output directory.

```sh
bundles="$src"
python -B "$WORK/ablations/collect.py" --bundle "$bundles/ablations/compact-results.json.gz" \
  --previous "$bundles/results/compact-results.json.gz" --dev "$WORK/prepared/native-dev" \
  --frozen "$ROOT/final-expansion" --output "$WORK/recomputed-ablation"
python -B "$WORK/confirmation/score_confirmation.py" \
  --bundle "$bundles/confirmation/compact-results.json.gz" --holdout "$WORK/confirmation/prepared" \
  --ablations "$bundles/ablations/compact-results.json.gz" --previous "$bundles/results/compact-results.json.gz" \
  --dev "$WORK/prepared/native-dev" --output "$WORK/recomputed-confirmation"
```
