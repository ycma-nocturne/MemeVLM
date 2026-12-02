# Scoring the MemeQA visual-input comparison

## Replay the published result

From the repository root or the extracted code package, use the directory that contains `code/` and `training/`. The scorer uses the Python 3.9+ standard library and the saved correct-image predictions for both trained arms and the frozen base. It reads the answer key separately from the questions used for inference.

```sh
follow=training/gpu/followup
python3 "$follow/visual/score_visual.py" --native "$follow/visual/inputs/test" \
  --archive "$follow/results/compact-results.json.gz" --base-run "$follow/visual/inputs/native-runs/base"
```

If you have the original private experiment workspace, the equivalent command below reads its archived files and saves both JSON and Markdown results.

```sh
follow=evidence/memeqa-real-followup-2026-11-25
frozen=team-handoffs/MemeVLM-Full-2026-11-22/evidence/final-expansion
work=$(mktemp -d)
python3 "$follow/visual/score_visual.py" \
  --native "$frozen/native" --archive "$follow/results/compact-results.json.gz" \
  --base-run "$frozen/native-runs/base" \
  --output "$work/original.json" --table "$work/original.md"
cat "$work/original.md"
```

Across the six selected adapters, mixed training averaged 55.15% and native training averaged 72.47% on 816 questions from 134 test images outside the pilot. The paired gain was +17.32 percentage points [14.66, 20.07]. Giving each of the four question types equal weight produces 46.58% and 70.29%, respectively. When you include the frozen base, its score appears at `orders.original.conditions.correct.per_run.base` in the JSON.

## Score new image conditions

In the original workspace example below, set `manifest` to the test manifest from `prepare_visual.py` and `runs` to the output root used by `run_visual.py`, which contains `test/{arm}-{seed}/{condition}/{order}/`. For a public checkout, use the shell setup and scoring commands in the [paired image control guide](README.md#run-and-score-the-six-matched-adapters).

```sh
python3 "$follow/visual/score_visual.py" \
  --native "$frozen/native" --manifest "$manifest" --runs "$runs" \
  --archive "$follow/results/compact-results.json.gz" \
  --conditions correct wrong none --orders original \
  --output "$work/visual.json" --table "$work/visual.md"
```

- Use `--archive` with recovered historical adapters to score the stored correct-image predictions in original option order. For retrained adapters, omit `--archive` and generate all conditions with the new weights. The scorer checks that checkpoint steps and adapter fingerprints match across views.
- Use `--conditions correct wrong` to compute `gain_correct_minus_wrong` and its paired confidence interval. Add `none` once the text-only runs cover the full cohort.
- Use `--orders original permuted` when both orders are complete. The scorer maps displayed letters back to the original answer options, reports both tables and counts agreement for predictions that parse in both orders.
- Use `--include-base` to score the frozen base in each requested condition. With `--base-run` and `--archive`, the scorer reads the historical base predictions for correct images in original order. The native-minus-mixed comparison uses only the fitted adapters.
- Use `--seeds 42` for a complete cohort at one seed. For development runs, use the development input and answer directory and the development manifest, omit `--archive` and specify the seeds you evaluated. Each included run must cover the whole cohort.

## Read the scores

All runs cover the same questions. An invalid answer counts as incorrect. For each arm and seed, the scorer reports accuracy over questions and macro accuracy over the four question types. The primary effect subtracts the native-minus-mixed gain on wrong images from the gain on correct images, with the options in their original order. The text-only condition and the permuted order give two further checks.

For each paired interval, the scorer resamples original images with replacement 10,000 times. All questions, conditions and seeds stay together for each image. The interval conditions on the fitted seeds and the fixed donor mapping. The JSON reports fractions. The Markdown table reports accuracies as percentages and differences in percentage points.

Run the scoring regression checks with `python3 -B -m unittest discover -s "$follow/visual" -p test_visual_scoring.py`.
