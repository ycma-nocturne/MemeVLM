# Paired MemeQA image controls

The main question is whether native MemeQA supervision improves use of the supplied image. For each condition, measure the accuracy gain of the native-data adapter (`real`) over the matched mixed-data adapter (`baseline`), averaged across training seeds 42, 43 and 44. The primary contrast subtracts the wrong-image gain from the correct-image gain, with a paired confidence interval clustered by the original image. The frozen test set contains 816 questions on 134 images outside the pilot. This is a retrospective diagnostic. The 96-question development set supports smoke tests.

## Prepare the two cohorts from the code ZIP

Extract `MemeVLM-Code.zip` and start **Bash** in its `MemeVLM/` directory, which contains `code/` and `training/`. Run the blocks below in the same shell. Point `PREP_PYTHON` at an environment with Python 3.12, NumPy 2.5.4 and Pillow 13.0.0. Set `VISUAL_WORK` to a persistent private work directory if the current directory is scratch space. The ZIP contains the benchmark question records and answer keys. View preparation reads only the native manifests and question records.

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

Obtain the three original ZIP files from the pinned SemEval source. Existing archives in `VISUAL_ARCHIVES` can be reused. The verification uses the SHA-256 values recorded by the data-preparation code. Keep extracted images in private research storage. [SemEval data and licensing](https://github.com/di-dimitrov/SEMEVAL-2021-task6-corpus#licensing) · [Pinned MemeQA annotations](https://github.com/npnkhoi/memeqa/tree/e48b332a02f7b25e08459dd7dcf69f19b430c621/data/none_minus)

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

Within each question type, each original image group is assigned a distinct donor from that type. All arms and seeds use the same mapping. The mapper excludes identical groups and project-defined near duplicates using RGB and perceptual hashes of full images, crops and reflections. Test preparation also loads [the reviewed template exclusion](test-template-exclusions.json). Supply `--exclude-pairs` to add reviewed group pairs for a separate sensitivity run in a new directory.

| Cohort | Questions | Original images | Image group × question type | Prepared manifest SHA-256 |
| --- | ---: | ---: | ---: | --- |
| dev | 96 | 96 | 96 | `39e7c9bd553d774b7b8542439ac9fd12a4ce586c4427f3f70bd7ff8f9ec337ed` |
| test | 816 | 134 | 282 | `7bac1b9b1f7338dc05bc6d05d759829d0b174ec021fd47bd203e9e2a7c155dca` |

On 2026-11-30, a single visual review screened all 279 distinct unordered original/donor pairs underlying the preliminary 282 test assignments. One pair used different photos but repeated the same side-by-side comparison of Melania Trump and Michelle Obama, preserving the cue for question `mqa-0638` about the meme's attitude toward Melania Trump. Its original image is `128_image.png`. The excluded donor was `415_image_batch_2.png` and the replacement is `29_image_batch_2.png`. Applying this exclusion before inference reassigned 55 image groups covering 67 Conditional Action Identification questions. All 55 new pairs received the same screen. The final mapping has 279 distinct unordered pairs. The review checked for recognizable repeated scenes and distinctive comparison templates. Shared people, topics and generic caption layouts can still occur.

To work in the full private project, use the same commands with `code_root` set to the absolute path of `MemeVLM/repository`, `visual` to `MemeVLM/evidence/memeqa-real-followup-2026-11-25/visual`, and `archives` to `MemeVLM/data/memeqa-sources`. Use `$visual/../prepared/native-dev` for `dev_native`. Under `MemeVLM/team-handoffs/MemeVLM-Full-2026-11-22/evidence/final-expansion`, use `native/` for `test_native` and `native-runs/base/` for `base_archive`. Set `selection="$visual/../results/selection.json"` and `archive="$visual/../results/compact-results.json.gz"`.

## Replay the existing correct-image result on CPU

After the first setup block, the packaged archive can be scored directly with Python's standard library. This needs no image downloads or checkpoints. It reproduces 55.15% mixed-training and 72.47% native-training mean accuracy, a gain of 17.32 percentage points on 816 questions. The archived outputs cover the correct images in original order. Wrong-image and text-only effects require new generations.

```sh
"$prep_python" "$visual/score_visual.py" --native "$test_native" \
  --archive "$archive" --base-run "$base_archive" \
  --output "$work/historical.json" --table "$work/historical.md"
```

## Check the requests and GPU setup

Preview two development requests per condition on CPU. The question, option order and instruction are identical across the three conditions. The text-only request contains only text. Previewing produces no model predictions.

```bash
for condition in correct wrong none; do
  "$prep_python" "$visual/run_visual.py" --code-root "$code_root" \
    --manifest "$work/prepared/dev/manifest.json" --condition "$condition" --preview 2
done
```

For inference, set `VLM_MODEL_DIR` to the pinned local Qwen3-VL-4B-Instruct, revision `ebb281ec70b05090aa6165b016eac8ec08e71b17`, and `VLM_FIT_DIR` to the experiment directory containing `runs/{baseline,real}-{42,43,44}/trainer/`. The adapter checkpoints are external to the ZIP. The selected historical steps are 75, 25 and 50 for `baseline`, and 97, 75 and 97 for `real`, in seed order. The runner verifies the adapter and configuration hashes, base weights, processor and tokenizer before generation. [Checkpoint recovery and fingerprints](WEIGHTS.md) · [Pinned base weights](https://huggingface.co/Qwen/Qwen3-VL-4B-Instruct/tree/ebb281ec70b05090aa6165b016eac8ec08e71b17)

Use a GPU allocation with native CUDA BF16 and the environment pinned by `training/gpu/eval/backend.py`. Set `GPU_PYTHON` to that interpreter. The historical experiment used `<experiment-root>/.venv-cuda/bin/python`, with the base in `<experiment-root>/model`. The inference environment includes Pillow 11.3.0. The preparation environment above uses Pillow 13.0.0.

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

The smoke test requests 12 new generations on the first invocation. `--limit` bounds additional development generations per invocation. Production evaluation always covers the entire test cohort.

## Run and score the six matched adapters

The following block runs all three conditions in original option order, writing the main contrast as soon as the wrong-image results finish. A single CUDA device can process the runs in sequence. Interrupted runs resume from their recorded prefix when the same command is repeated.

Choose the correct-image reference before running the block:

- **Fresh** is the default. Each selected adapter generates all three conditions. For newly trained adapters, set `VISUAL_SELECTION` to the new `data-dev-comparison.json` before the setup block, and use a new `VISUAL_WORK` directory.
- **Historical** reuses the archived correct-image/original-order predictions in the ZIP. Set `CORRECT_SOURCE=historical` only when the recovered adapter/config hashes match the original selection. The scorer validates their identities, checkpoint steps, cohort, prompt, policy and base model files across conditions.
- To evaluate the frozen base alongside both arms, set `INCLUDE_BASE=1`. With the historical reference, the scorer selects the same 816 questions from the archived 1,027-question full-image base run. The base adds a descriptive comparison and has no role in the paired adapter gain.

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

Read `priority.md` for the correct-minus-wrong difference in training gains and its 95% interval. `visual.md` adds the text-only contrast. Scoring keeps invalid answers in the denominator and resamples original images with all their questions, conditions and seeds together. A positive primary contrast indicates greater dependence of the native arm's advantage on matching image content under this donor assignment. The test measures sensitivity to image substitution. [Scoring and archive replay](SCORING.md)

For the secondary option-order check, the frozen permutation moves all four positions in every question. The scorer maps each displayed answer back to its original option identity and reports semantic agreement. This block adds 14,688 new generations for the six adapters, or 17,136 with the base, in either reference mode.

```bash
for condition in correct wrong none; do run_condition "$condition" permuted; done
score order-sensitivity --conditions correct wrong none --orders original permuted
```

Outputs are stored at `$work/runs/<split>/<arm[-seed]>/<condition>/<order>/`. Each run records its binding, original and supplied image paths, response text, token IDs, stop reason, displayed and semantic letters, and completion counts. The historic image backend generates correct-image and wrong-image answers. Text-only generation uses the same model, tokenizer, decoding configuration and strict answer parser. Failed parses have a null choice.

The batch-4, rank-8 demo has a separate training recipe. To evaluate it independently, use `--arm batch4 --seed 42`, adapter `$fit/ablations/runs/batch4-42/trainer/checkpoint-193`, and `--selection "$visual/../confirmation/compact-results.json.gz"`. Its predictions are outside the two-arm score.
