# Paired MemeQA image controls

Does training on MemeQA make an adapter more sensitive to the image supplied with a question? This retrospective experiment uses 816 questions on 134 test images outside the pilot. A separate 96-question development set supports smoke tests.

For each image condition, subtract the mixed-data adapter's accuracy (`baseline`) from the native-data adapter's accuracy (`real`) and average across seeds 42, 43 and 44. The primary comparison asks how much of that gain disappears when a wrong image replaces the correct one. Its paired confidence interval treats the original image as the sampling unit.

## Prepare the two cohorts from the code ZIP

Start Bash at the root of the public checkout, or extract `MemeVLM-Code.zip` and open its `MemeVLM/` directory. You should see `code/` and `training/`. Run the blocks in the same shell. Set `PREP_PYTHON` to a Python 3.12 interpreter with NumPy 2.5.4 and Pillow 13.0.0. If you are on scratch storage, point `VISUAL_WORK` to a persistent private work directory. The release includes the questions and answer keys. To prepare the image conditions, the script reads the questions and native manifests and loads the images from the SemEval archives. The scorer reads the answer keys later.

```bash
set -euo pipefail
code_root="$PWD"
visual="$code_root/training/gpu/followup/visual"
work="${VISUAL_WORK:-$PWD/visual-work}"
prep_python="${PREP_PYTHON:-python3}"
archives="${VISUAL_ARCHIVES:-$work/source-archives}"
dev_native="$visual/inputs/dev"
test_native="$visual/inputs/test"
selection="${VISUAL_SELECTION:-$visual/inputs/selection.json}"
archive="$visual/../results/compact-results.json.gz"
base_archive="$visual/inputs/native-runs/base"
mkdir -p "$archives" "$work"
```

Fetch the three ZIP archives from the pinned SemEval revision, or point `VISUAL_ARCHIVES` to copies you already have. The command checks each SHA-256 against the value in the preparation script. Keep the extracted images in private research storage. [SemEval data and licensing](https://github.com/di-dimitrov/SEMEVAL-2021-task6-corpus#licensing) · [Pinned MemeQA annotations](https://github.com/npnkhoi/memeqa/tree/e48b332a02f7b25e08459dd7dcf69f19b430c621/data/none_minus)

```bash
revision=796b32fa76b7a5814a48d1870d163058e81e4ce1
upstream="https://raw.githubusercontent.com/di-dimitrov/SEMEVAL-2021-task6-corpus/$revision/data"
for split in training dev test; do
  path="$archives/semeval-$split.zip"
  if [[ ! -f "$path" ]]; then
    curl --fail --location --retry 3 "$upstream/${split}_set_task3.zip" --output "$path.part"
    mv "$path.part" "$path"
  fi
done
"$prep_python" - "$visual/.." "$archives" <<'PY'
from hashlib import file_digest
from pathlib import Path
import sys
sys.path.insert(0, sys.argv[1])
from prepare_data import ARCHIVE_DIGESTS
for split, expected in ARCHIVE_DIGESTS.items():
    path = Path(sys.argv[2]) / f"semeval-{split}.zip"
    with path.open("rb") as stream:
        if file_digest(stream, "sha256").hexdigest() != expected:
            raise SystemExit(f"Archive digest differs; replace {path} and retry")
PY
for split in dev test; do
  native="$dev_native"
  if [[ "$split" == test ]]; then native="$test_native"; fi
  "$prep_python" "$visual/prepare_visual.py" --split "$split" \
    --native "$native" --archives "$archives" --out "$work/prepared/$split"
  cmp "$visual/frozen/$split/manifest.json" "$work/prepared/$split/manifest.json"
done
"$prep_python" "$visual/test_visual_inputs.py"
```

For each question type, the script assigns each original image group a distinct donor of the same type. Every adapter and seed uses the same assignment. The script excludes identical groups and near duplicates by comparing RGB and perceptual hashes of whole images, crops and reflections. It also applies [the reviewed template exclusion](test-template-exclusions.json) on the test set. For a separate sensitivity analysis, pass further reviewed pairs with `--exclude-pairs` and write the new mapping to a fresh directory.

| Cohort | Questions | Original images | Image group × question type | Prepared manifest SHA-256 |
| --- | ---: | ---: | ---: | --- |
| dev | 96 | 96 | 96 | `39e7c9bd553d774b7b8542439ac9fd12a4ce586c4427f3f70bd7ff8f9ec337ed` |
| test | 816 | 134 | 282 | `7bac1b9b1f7338dc05bc6d05d759829d0b174ec021fd47bd203e9e2a7c155dca` |

In a single visual review on 2026-11-30, we inspected all 279 distinct unordered pairs behind the preliminary 282 test assignments. One donor repeated a side-by-side comparison of Melania Trump and Michelle Obama. Although the photos differed, the donor preserved the cue for question `mqa-0638`, which asks about the meme's attitude toward Melania Trump. For the original image `128_image.png`, we excluded `415_image_batch_2.png` and used `29_image_batch_2.png` instead.

Applying this exclusion before inference reassigned 55 image groups covering 67 Conditional Action Identification questions. We screened all 55 new pairs for repeated scenes and distinctive comparison templates. The final mapping contains 279 distinct unordered pairs. People, topics and generic caption layouts can still recur.

<details>
<summary>Paths in the original private workspace</summary>

Set `code_root` to the absolute path of `MemeVLM/repository`, `visual` to `MemeVLM/evidence/memeqa-real-followup-2026-11-25/visual`, and `archives` to `MemeVLM/data/memeqa-sources`. Use `$visual/../prepared/native-dev` for `dev_native`. Under `MemeVLM/team-handoffs/MemeVLM-Full-2026-11-22/evidence/final-expansion`, use `native/` for `test_native` and `native-runs/base/` for `base_archive`. Set `selection="$visual/../results/selection.json"` and `archive="$visual/../results/compact-results.json.gz"`.

</details>

## Replay the existing correct-image result on CPU

Run the first shell setup block, then the command below. Python's standard library can score the saved predictions without images or checkpoints. With the correct images and original option order, mixed training averaged 55.15% and native training averaged 72.47% on 816 questions. The paired gain was 17.32 percentage points. Measuring the wrong-image and text-only effects requires fresh predictions.

```sh
"$prep_python" "$visual/score_visual.py" --native "$test_native" \
  --archive "$archive" --base-run "$base_archive" \
  --output "$work/historical.json" --table "$work/historical.md"
```

## Check the requests and GPU setup

Preview two development requests for each condition on CPU. The preview shows the question, option order and instruction that all three conditions share. The text-only request omits the image. This step builds requests without running the model.

```bash
for condition in correct wrong none; do
  "$prep_python" "$visual/run_visual.py" --code-root "$code_root" \
    --manifest "$work/prepared/dev/manifest.json" --condition "$condition" --preview 2
done
```

Set `VLM_MODEL_DIR` to a local copy of Qwen3-VL-4B-Instruct at revision `ebb281ec70b05090aa6165b016eac8ec08e71b17`. Set `VLM_FIT_DIR` to the experiment directory with `runs/{baseline,real}-{42,43,44}/trainer/`. Supply the adapter checkpoints separately. In seed order, the original run selected steps 75, 25 and 50 for `baseline` and 97, 75 and 97 for `real`. Before generation, the runner checks the adapter and configuration hashes, base weights, processor and tokenizer. [Checkpoint recovery and fingerprints](WEIGHTS.md) · [Pinned base weights](https://huggingface.co/Qwen/Qwen3-VL-4B-Instruct/tree/ebb281ec70b05090aa6165b016eac8ec08e71b17)

Use a CUDA GPU with native BF16 support. Set `GPU_PYTHON` to the interpreter for the environment pinned in `training/gpu/eval/backend.py`. The original run used `<experiment-root>/.venv-cuda/bin/python` and loaded the base from `<experiment-root>/model`. Use Pillow 11.3.0 for inference and Pillow 13.0.0 for preparation.

```bash
gpu_python="${GPU_PYTHON:-python3}"
model="${VLM_MODEL_DIR:?Set VLM_MODEL_DIR to the pinned local model directory}"
fit="${VLM_FIT_DIR:?Set VLM_FIT_DIR to the directory containing runs/}"
selected_step() {
  "$prep_python" -c 'import json, sys; print(json.load(open(sys.argv[1]))["checkpoints"][sys.argv[2]][sys.argv[3]]["step"])' \
    "$selection" "$1" "$2"
}
run_adapter() {
  local arm="$1" seed="$2" split="$3" condition="$4" step
  shift 4
  step=$(selected_step "$arm" "$seed")
  "$gpu_python" "$visual/run_visual.py" --code-root "$code_root" \
    --manifest "$work/prepared/$split/manifest.json" --condition "$condition" \
    --arm "$arm" --seed "$seed" --model "$model" --selection "$selection" \
    --adapter "$fit/runs/$arm-$seed/trainer/checkpoint-$step" --out "$work/runs" "$@"
}
for condition in correct wrong none; do
  run_adapter real 42 dev "$condition" --limit 4
done
```

The smoke test generates 12 answers on its first run. On later runs, `--limit` caps the number of additional development answers per invocation. Test evaluation covers the full cohort.

## Run and score the six matched adapters

One CUDA GPU can run all six adapters in sequence. The commands keep the original option order and write the primary comparison as soon as the wrong-image predictions finish. Rerunning an interrupted command resumes at the first unfinished question.

Choose how to obtain correct-image predictions before starting the run.

- By default, each adapter generates fresh answers for all three image conditions. For retrained adapters, set `VISUAL_SELECTION` to the new `data-dev-comparison.json` before the setup block and use a fresh `VISUAL_WORK` directory.
- Set `CORRECT_SOURCE=historical` to reuse the release's correct-image answers in original option order. Use this mode only with recovered adapters whose weight and configuration hashes match the original selection. Across image conditions, the scorer checks adapter identity, checkpoint step, cohort, prompt, policy and base model files.
- Set `INCLUDE_BASE=1` to add the frozen base as a descriptive comparison. In historical mode the scorer selects the same 816 questions from the archived full-image base run of 1,027 questions. The paired gain uses the two adapter arms only.

| Original-order test job | Fresh correct reference | Archived correct reference |
| --- | ---: | ---: |
| Six adapters through the primary correct/wrong contrast | 9,792 new generations | 4,896 new generations |
| Six adapters through all three conditions | 14,688 | 9,792 |
| Six adapters plus frozen base through all three conditions | 17,136 | 11,424 |

```bash
correct_source="${CORRECT_SOURCE:-fresh}"
include_base="${INCLUDE_BASE:-0}"
case "$correct_source" in fresh|historical) ;; *) echo 'CORRECT_SOURCE must be fresh or historical' >&2; exit 2 ;; esac
case "$include_base" in 0|1) ;; *) echo 'INCLUDE_BASE must be 0 or 1' >&2; exit 2 ;; esac
score_args=(--seeds 42 43 44)
if [[ "$correct_source" == historical ]]; then
  score_args+=(--archive "$archive")
  if [[ "$include_base" == 1 ]]; then score_args+=(--base-run "$base_archive"); fi
fi
if [[ "$include_base" == 1 ]]; then score_args+=(--include-base); fi
run_condition() {
  local condition="$1" order="$2" arm seed
  for arm in baseline real; do
    for seed in 42 43 44; do
      run_adapter "$arm" "$seed" test "$condition" --order "$order"
    done
  done
  if [[ "$include_base" == 1 ]]; then
    "$gpu_python" "$visual/run_visual.py" --code-root "$code_root" \
      --manifest "$work/prepared/test/manifest.json" --condition "$condition" --order "$order" \
      --arm base --model "$model" --out "$work/runs"
  fi
}
score() {
  local label="$1"
  shift
  "$prep_python" "$visual/score_visual.py" --native "$test_native" \
    --manifest "$work/prepared/test/manifest.json" --runs "$work/runs" \
    "${score_args[@]}" --output "$work/$label.json" --table "$work/$label.md" "$@"
}
if [[ "$correct_source" == fresh ]]; then run_condition correct original; fi
run_condition wrong original
score priority --conditions correct wrong --orders original
run_condition none original
score visual --conditions correct wrong none --orders original
```

In `priority.md`, a positive correct-minus-wrong contrast means the native adapter gained more over mixed training with the correct images than with the assigned donors. The file reports the contrast and its 95% interval. `visual.md` also reports the text-only contrast. Invalid answers count toward the denominator. The bootstrap resamples original images and keeps each image's questions, conditions and seeds together. This measures sensitivity to the specific image substitutions in the donor map. [Scoring and archive replay](SCORING.md)

To test sensitivity to option order, run the fixed permutation. It moves all four options in every question. The scorer maps displayed answers back to their original options and counts agreement. This adds 14,688 generations for six adapters, or 17,136 with the frozen base, in either reference mode.

```bash
for condition in correct wrong none; do run_condition "$condition" permuted; done
score order-sensitivity --conditions correct wrong none --orders original permuted
```

The runner writes to `$work/runs/<split>/<arm[-seed]>/<condition>/<order>/`. Each run records its binding, original and supplied image paths, response text, token IDs, stop reason, displayed and semantic answer letters, and completion counts. Correct-image and wrong-image runs use the original image backend. Text-only runs use the same model, tokenizer, decoding settings and answer parser. The parser records a null choice for an invalid answer.

The batch-4, rank-8 demo uses a separate recipe. To run it, set `--arm batch4 --seed 42`, use adapter `$fit/ablations/runs/batch4-42/trainer/checkpoint-193`, and pass `--selection "$visual/../confirmation/compact-results.json.gz"`. The two-arm score excludes the demo predictions.
