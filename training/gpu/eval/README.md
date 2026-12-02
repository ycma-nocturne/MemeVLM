# English paired evaluation

Does the model change its answer when the punchline changes and keep it when only a corner mark changes? This evaluation compares Qwen3-VL-4B-Instruct with its selected LoRA adapter on 32 held-out English families from `training/bilingual/` (96 images).

Each family has an original image, a target edit, and a sham edit. The target changes the relation between the setup and punchline. The sham preserves the original answer. Both models see the same English prompt and option order for all three images. Seed 6000 sets the family order. The correct choice rotates through A to D within each split.

## Run

Start at the project root with the CUDA environment from [GPU training](../README.md) and the [English corpus](../../bilingual/README.md) rebuilt in `training/bilingual/`. The recorded runs used BF16 and greedy decoding with sampling disabled.

Set `MODEL` to the verified local Qwen snapshot and `DATASET` to the verified training export. Set `ADAPTER_RUN` to the completed training run that contains `selected-adapter.json` and `trainer/`.

```sh
eval_script=training/gpu/eval/run_eval.py
work=/path/to/evaluation-output
mkdir -p "$work"

python "$eval_script" freeze --model "$MODEL" --dataset "$DATASET" \
  --adapter-run "$ADAPTER_RUN" --freeze "$work/freeze.json"

for arm in base adapter; do
  python "$eval_script" run --split test --arm "$arm" \
    --model "$MODEL" --dataset "$DATASET" --adapter-run "$ADAPTER_RUN" \
    --freeze "$work/freeze.json" --runs "$work/runs"
done

python "$eval_script" score --split test --freeze "$work/freeze.json" \
  --runs "$work/runs" --output "$work/test-scores.json"
```

After an interruption, repeat the same run command. The ledger keeps completed results, marks any unresolved dispatch as interrupted, and continues with cases it has yet to dispatch. Keep the freeze file, scores, run receipts, and raw event ledgers together. The recorded CUDA results depend on the software and GPU environment.

## Scoring

For each image, the model returns one JSON object with a yes/no cue, a relation choice from A to D, and a short explanation. The scorer checks the cue and relation against the answer key and checks that the explanation is present. A family passes only if all three variants pass. Failed runs and invalid responses count in the planned denominator.

The score file lists that denominator, format validity, counts by variant, and paired outcomes by family. It also reports the difference between the adapter and base scores.

[Qwen snapshot](https://huggingface.co/Qwen/Qwen3-VL-4B-Instruct/tree/ebb281ec70b05090aa6165b016eac8ec08e71b17) · [Transformers 4.57.1](https://github.com/huggingface/transformers/tree/v4.57.1/src/transformers/models/qwen3_vl) · [PEFT 0.18.1](https://github.com/huggingface/peft/blob/v0.18.1/src/peft/peft_model.py)

## Replay saved scores

Use the archived freeze file and both test ledgers in `training/gpu/expansion/records/evaluation/` as inputs to the `score` command above. Choose a new output path. Scoring runs on CPU with the dependencies in `code/requirements-cpu.txt`.

The supplementary scorer accepts a response wrapped in a single JSON code fence. It strips that fence and applies the same scoring rules. From the project root, stage a copy of the `evaluation/` records in a fresh working directory. The last command compares the new scores with the archived output.

~~~sh
REPO="$PWD"
EVIDENCE="$REPO/training/gpu/expansion/records/evaluation"
CORPUS="$REPO/training/bilingual"
work=$(mktemp -d)
mkdir "$work/evaluation"
ln -s "$REPO" "$work/project"
ln -s "$CORPUS" "$work/evaluation/english-corpus"
ln -s "$EVIDENCE/runs" "$work/evaluation/runs"
cp "$EVIDENCE/analysis-plan.json" "$EVIDENCE/freeze.json" "$work/evaluation/"
cp "$REPO/training/gpu/eval/score_supplement.py" "$work/evaluation/"
PYTHONPATH="$REPO/code" python -B "$work/evaluation/score_supplement.py"
cmp "$work/evaluation/supplementary-scores.json" "$EVIDENCE/supplementary-scores.json"
~~~
