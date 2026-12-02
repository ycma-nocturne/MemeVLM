# Reproduce the study

This guide runs the frozen Qwen models and the InternVL judge on MemeBench. Complete [setup](../README.md#set-up), then start at the root of the public checkout or extracted `MemeVLM/` directory.

## 1. Verify the inputs

The repository includes the study manifests and the data needed to recreate the team's edits. Run the following once to restore the images.

```bash
python3.12 -m venv .venv-images
.venv-images/bin/python -m pip install Pillow==13.0.0
.venv-images/bin/python data/restore_memebench.py
```

The script downloads the metadata and 60 original images from the pinned MemeBench revision. It reconstructs each edit from a crop and a lossless RGB difference, then verifies every file against its SHA-256. To restore from a local mirror, use the layout below and pass `--mirror /path/to/data/assets`.

Keep the image preparation environment separate from the GPU environments. For the next block, activate the analysis environment from setup and start at the project root. If your restored inputs are elsewhere, set `MEMEVLM_STUDY_ROOT` to their study root.

| Path under the study root | Contents |
| --- | --- |
| `data/study/{config,selection,hints,pairs}.json` | Pilot configuration, split, background hints, and triple definitions with scoring references |
| `data/assets/candidates/raw/memebench-metadata.jsonl` | Pinned upstream metadata |
| `data/assets/<image_path>` | 60 originals listed in `selection.json` and 45 triple images listed under `variants` in `pairs.json` |

Six entries in `data/study/selection.json` store the original pilot shortlist digest in `source_receipt_sha256` (`74c715c4e6c161327bb623f2de2d3dd2b8a49840fdd610c65c7c0d38ba60004a`). The published `data/assets/candidates/pilot-shortlist.jsonl` uses project-relative paths for eight image-decoder receipts. That file has SHA-256 `d5643bd50b8ef091b9ca755985d88098f3f8af06d98b43d112898cc0a3508348`. The individual image hashes match in both versions.

We selected facts from MemeBench (Wang et al.) for the factual hints and paired its original checklists with our study conditions. These adapted annotations retain the [CC BY-NC-SA 4.0 license](https://creativecommons.org/licenses/by-nc-sa/4.0/). The original artwork belongs to its respective creators. To recover an original image, follow `source_image_url` and check its `image_sha256` in `selection.json`. The pinned metadata file has SHA-256 `9abb2951ea6f2e681207e4b2917514f69e4c5b45426ef9fbc5326bbdfa837010`. [Dataset card](https://huggingface.co/datasets/anonymous-neurips-2026/memebench) · [Pinned metadata](https://huggingface.co/datasets/anonymous-neurips-2026/memebench/resolve/d421198c5fd8108b17d336a5d1e8a7c229bd2b1f/metadata.jsonl)

```bash
repo="$PWD"
study_root="${MEMEVLM_STUDY_ROOT:-$repo}"
study="$study_root/data/study"
assets="$study_root/data/assets"
work="$repo/local"
prepared="$work/prepared"
runs="$work/runs"
mkdir -p "$work"
# Run once, before preparing the data or generating any judge answers.
cp -R "$repo/code" "$work/code"
patch -d "$work/code" -p1 < "$repo/repro/chinese/numbered-span-judge.patch"
export PYTHONPATH="$work/code"
cd "$work/code"

python -m meme_study.reference_cli prepare \
  --metadata "$assets/candidates/raw/memebench-metadata.jsonl" \
  --selection "$study/selection.json" --hints "$study/hints.json" \
  --pairs "$study/pairs.json" --config "$repo/repro/chinese/frozen-judge-config.json" \
  --data-root "$assets" --output "$prepared"

python -m meme_study.reference_cli inspect --prepared "$prepared" --data-root "$assets"
```

`prepare` writes to a new output directory. Use `inspect` to check an existing one. For the published run, expect 105 image checks, 830 planned calls, a cap of 913 attempts and `prepared_sha256` equal to `78e9614648bd16603ea52190819914b5acdad8434ace3aff9074ef0f5729b8dd`. The frozen test profile gives the judge numbered answer spans during inference. The pilot configuration in `data/study/config.json` predates calibration.

## 2. Run development jobs on CUDA

On the GPU host, use separate Python environments for Qwen and InternVL. Install a compatible CUDA build of PyTorch and torchvision in each environment. Set `QWEN_PY` and `INTERNVL_PY` to the corresponding Python executables. The commands below install the shared dependencies and the required Transformers version for each model (`4.57.1` for Qwen, `4.48.3` for InternVL).

```bash
"$QWEN_PY" -m pip install -r requirements-reference-gpu.txt 'transformers==4.57.1'
"$INTERNVL_PY" -m pip install -r requirements-reference-gpu.txt 'transformers==4.48.3'
```

For the development pilot, record the code commit, input hash, checkpoint revisions, CUDA and driver versions, GPU and installed dependency versions. The adapters pin their checkpoint revisions. Keep the same `runs` directory and adjacent `runs.profiles` directory throughout the experiment.

Qwen uses greedy decoding with the checkpoint generation defaults disabled. Start a fresh ledger if an earlier run used those defaults.

```bash
q4=Qwen/Qwen3-VL-4B-Instruct
q8=Qwen/Qwen3-VL-8B-Instruct
judge=OpenGVLab/InternVL3-9B

for model in "$q4" "$q8"; do
  "$QWEN_PY" -m meme_study.reference_cli run \
    --prepared "$prepared" --data-root "$assets" --runs "$runs" \
    --model "$model" --task explanation --split dev --max-jobs 3
done
```

After the pilot, run each model on the full development split. Start the judge once both models have a terminal record for every explanation. To resume a stage, point it at the same ledger.

```bash
split=dev
(
  set -e
  for model in "$q4" "$q8"; do
    for task in explanation pair; do
      bash scripts/reference_job.sh "$QWEN_PY" "$prepared" "$assets" "$runs" \
        "$model" "$task" "$split"
    done
  done
  bash scripts/reference_job.sh "$INTERNVL_PY" "$prepared" "$assets" "$runs" \
    "$judge" judge "$split"
)
```

## 3. Score, audit, and export

On NFS mounts that lack exclusive directory rename support, copy the run ledger and its adjacent profiles to a local filesystem before exporting.

```bash
python -m meme_study.reference_cli score --prepared "$prepared" --runs "$runs" \
  --output "$work/scores-dev" --allow-partial --allow-judge-json-fence
python -m meme_study.reference_cli audit --scores "$work/scores-dev" \
  --output "$work/audit-dev" --model-ids "$q4" "$q8" --phase dev
```

For a new human review, ask two reviewers to score the 10 blinded development explanations independently. Then repeat the full-stage commands with `split=test`, using the same frozen preparation and shared run ledger. The scorer accepts a single JSON fence around a complete response and requires every checklist ID and valid evidence.

After the test run, write the exports to fresh directories. Give the 20 blinded test explanations to the two reviewers for independent scoring and keep both rating files with the run records. To reproduce the published Chinese coverage estimates and reviewer aggregates, follow the [frozen numbered-span and citation replay instructions](../repro/chinese/README.md).

```bash
scores="$work/scores"
python -m meme_study.reference_cli score --prepared "$prepared" --runs "$runs" --output "$scores" --allow-judge-json-fence
python -m meme_study.reference_cli audit --scores "$scores" --output "$work/audit-test" \
  --model-ids "$q4" "$q8" --phase test
python -m meme_study.reference_cli analyze --scores "$scores" --output "$work/analysis"
python -m meme_study.reference_cli report-results --scores "$scores" --output "$work/report"
python -m meme_study.reference_cli costs --runs "$runs" --output "$work/costs"
```
