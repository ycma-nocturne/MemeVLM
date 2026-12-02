# Reproduce the study

Start at the root of the repository or extracted `MemeVLM/` directory and complete [setup](../README.md#set-up).

## 1. Verify the inputs

The release includes the frozen study manifests and a compact record of the team's edits. From the project root, restore the research inputs once:

```bash
python3.12 -m venv .venv-images
.venv-images/bin/python -m pip install Pillow==13.0.0
.venv-images/bin/python data/restore_memebench.py
```

The command fetches 60 originals and the metadata from the fixed MemeBench revision. It reconstructs each edit using a crop and a lossless RGB difference against its source, and checks every file against the released SHA-256. An existing mirror with the layout below can be used offline via `--mirror /path/to/data/assets`. Keep this preparation environment separate from the GPU environments. For the commands below, activate the analysis environment from setup and stay in the project root. Set `MEMEVLM_STUDY_ROOT` when using restored inputs from another directory.

| Path under the study root | Contents |
| --- | --- |
| `data/study/{config,selection,hints,pairs}.json` | Pilot configuration, split, background hints, and triple definitions with scoring references |
| `data/assets/candidates/raw/memebench-metadata.jsonl` | Pinned upstream metadata |
| `data/assets/<image_path>` | 60 originals listed in `selection.json` and 45 triple images listed under `variants` in `pairs.json` |

Six entries in `data/study/selection.json` record the SHA-256 of the original pilot shortlist as `source_receipt_sha256` (`74c715c4e6c161327bb623f2de2d3dd2b8a49840fdd610c65c7c0d38ba60004a`). In the distributed `data/assets/candidates/pilot-shortlist.jsonl`, the eight image-decoder receipts use the recorded project-relative paths. Its SHA-256 is `d5643bd50b8ef091b9ca755985d88098f3f8af06d98b43d112898cc0a3508348`. The per-image hashes are identical in both versions.

The study subset uses annotations from MemeBench (Wang et al.). We selected source facts for the factual hints and paired the original checklists with our study conditions. These adapted annotations retain the [CC BY-NC-SA 4.0 license](https://creativecommons.org/licenses/by-nc-sa/4.0/). Rights in the original artwork remain with its respective creators. To recover an upstream original, use `source_image_url` and verify `image_sha256` in `selection.json`. The pinned metadata file has SHA-256 `9abb2951ea6f2e681207e4b2917514f69e4c5b45426ef9fbc5326bbdfa837010`. [Dataset card](https://huggingface.co/datasets/anonymous-neurips-2026/memebench) · [Pinned metadata](https://huggingface.co/datasets/anonymous-neurips-2026/memebench/resolve/d421198c5fd8108b17d336a5d1e8a7c229bd2b1f/metadata.jsonl)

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

`prepare` requires a new output directory. Use `inspect` on subsequent checks. The frozen preparation used by the report yields 105 image checks, 830 planned calls, an attempt cap of 913, and `prepared_sha256` equal to `78e9614648bd16603ea52190819914b5acdad8434ace3aff9074ef0f5729b8dd`. Its split-specific profile gives the test judge numbered answer spans during inference. The pilot configuration in `data/study/config.json` predates calibration.

## 2. Run development jobs on CUDA

Create separate Python environments for Qwen and InternVL on the GPU host. Install a compatible CUDA-enabled PyTorch and torchvision pair in both, then install the shared dependencies with Transformers `4.57.1` for Qwen and `4.48.3` for InternVL. Set `QWEN_PY` and `INTERNVL_PY` to those Python executables.

```bash
"$QWEN_PY" -m pip install -r requirements-reference-gpu.txt 'transformers==4.57.1'
"$INTERNVL_PY" -m pip install -r requirements-reference-gpu.txt 'transformers==4.48.3'
```

Run a development pilot and record the code commit, input hash, checkpoint revisions, CUDA and driver versions, GPU, and resolved dependencies. The adapters pin checkpoint revisions. Keep one `runs` directory and its adjacent `runs.profiles` directory for all stages.

Qwen runs with greedy decoding and disables checkpoint generation defaults. Start a fresh ledger if existing Qwen outputs used checkpoint defaults.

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

Continue the full development split after the pilot. Run the judge after both models have terminal explanation records. Resuming a stage uses the same ledger.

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

For NFS mounts without exclusive directory rename support, copy the ledger and its adjacent profiles to a local filesystem and run these exports there.

```bash
python -m meme_study.reference_cli score --prepared "$prepared" --runs "$runs" \
  --output "$work/scores-dev" --allow-partial --allow-judge-json-fence
python -m meme_study.reference_cli audit --scores "$work/scores-dev" \
  --output "$work/audit-dev" --model-ids "$q4" "$q8" --phase dev
```

For a new human review, have two reviewers score the 10 blinded development explanations independently. Repeat the full-stage commands with `split=test`, keeping the same frozen preparation and shared run ledger. The report’s scoring policy accepts a single JSON fence around a complete response and requires every checklist ID and valid evidence.

Once the test run is complete, use fresh output directories. Export the 20 blinded test explanations for independent review and retain the two rating files with the run records. See the [frozen numbered-span and citation replay instructions](../repro/chinese/README.md) to reproduce the reported Chinese coverage and reviewer aggregates.

```bash
scores="$work/scores"
python -m meme_study.reference_cli score --prepared "$prepared" --runs "$runs" --output "$scores" --allow-judge-json-fence
python -m meme_study.reference_cli audit --scores "$scores" --output "$work/audit-test" \
  --model-ids "$q4" "$q8" --phase test
python -m meme_study.reference_cli analyze --scores "$scores" --output "$work/analysis"
python -m meme_study.reference_cli report-results --scores "$scores" --output "$work/report"
python -m meme_study.reference_cli costs --runs "$runs" --output "$work/costs"
```
