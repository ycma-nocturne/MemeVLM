# MemeQA transfer evaluation

This pilot compares the base 4B model with its adapter on 32 distinct images from the authors' MemeQA **None− test split**. With seed 6000 it selects one four-option question per image, keeps the source wording of each question and option, and balances the correct choices across A to D. Both models receive the same image and question. The runner requests one choice in a single-key JSON object and scores it by exact match.

## Prepare the inputs

Start at the repository root with Python 3.12 and Pillow 13.0.0 on CPU. First [restore the 956 project images](../../README.md#export-training-data) used to check for overlap. The SemEval archives provide the source images for research use.

~~~sh
repo="$PWD"
work=$(mktemp -d)
python3.12 -m venv "$work/prepare-env"
"$work/prepare-env/bin/python" -m pip install Pillow==13.0.0
cd "$work"

mqa=e48b332a02f7b25e08459dd7dcf69f19b430c621
sem=796b32fa76b7a5814a48d1870d163058e81e4ce1
curl -fLsS --retry 2 \
  "https://raw.githubusercontent.com/npnkhoi/memeqa/$mqa/data/none_minus/test.json" \
  -o memeqa-test.json
for split in training dev test; do
  curl -fLsS --retry 2 \
    "https://raw.githubusercontent.com/di-dimitrov/SEMEVAL-2021-task6-corpus/$sem/data/${split}_set_task3.zip" \
    -o "semeval-$split.zip"
done

shasum -a 256 -c <<'SHA256'
ca22300a959293a0ff32206855151499ab22e8ba1065800b33cfcef303ef2a2e  memeqa-test.json
402de437a0952fb1b6bdb578d8eb42b08cb78809de60a494abcd55d093a9dcf9  semeval-training.zip
83fc1fa124a2132bafadd78e6557bd2bd7bac3628a2d0bf276bed1becfb675e5  semeval-dev.zip
6200b07851798e99a06a3ab499dab24f711e06fd4ad7e4ba3f41d3d59b69fe88  semeval-test.zip
SHA256

"$work/prepare-env/bin/python" "$repo/training/gpu/eval/memeqa/prepare.py" "${PROJECT:-$repo}"
~~~

The script writes the sample to `frozen/` and records how many project images it checked. With the restored checkout, the count is 956. If those images are in a different checkout, point `PROJECT` to that directory. Keep the generated images and answer keys in the working directory.

## Run the comparison

Use the [pinned 4B CUDA environment](../../README.md). Set `REPO` to the checkout and `INPUT` to the prepared `frozen/` directory. Use the pinned local model snapshot for `MODEL` and the selected adapter run for `ADAPTER_RUN`. Point `PRIOR_FREEZE` to the freeze file from the [paired English evaluation](../README.md). Choose a new `OUTPUT` directory under an existing parent.

~~~sh
python -B "$REPO/training/gpu/eval/memeqa/run_memeqa.py" \
  --data "$INPUT" --output "$OUTPUT" --project "$REPO" \
  --model "$MODEL" --adapter-run "$ADAPTER_RUN" --prior-freeze "$PRIOR_FREEZE"
~~~

The runner verifies the base model and adapter against the earlier freeze. In the recorded pilot, the base answered 13 of 32 questions correctly and the adapter answered 17. To recompute those counts from the original responses, use the MemeQA response ledgers and scoring files from the team handoff. To score a run you generated, assemble its files as described below.

~~~sh
python -B "$REPO/training/gpu/eval/memeqa/score_saved.py" "$EVIDENCE"
~~~

`EVIDENCE` is the MemeQA evidence directory from the handoff or the scoring directory for your own run. For your own run, copy `gold.jsonl` and `manifest.json` from `INPUT` into `OUTPUT`. Name the copied manifest `selection-manifest.json` and place the exact `run_memeqa.py` used for inference in `OUTPUT`. Use `OUTPUT` as `EVIDENCE` for the command above.

[MemeQA paper](https://aclanthology.org/2025.acl-long.927/) · [Author repository](https://github.com/npnkhoi/memeqa) · [SemEval research terms](https://github.com/di-dimitrov/SEMEVAL-2021-task6-corpus#licensing)
