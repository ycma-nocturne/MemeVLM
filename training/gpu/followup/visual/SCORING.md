# Scoring the MemeQA visual-input comparison

In an extracted code package, run the following from the directory containing `code/` and `training/`. The package contains the original normal-image predictions for both trained arms and the frozen base.

```sh
follow=training/gpu/followup
python3 "$follow/visual/score_visual.py" --native "$follow/visual/inputs/test" \
  --archive "$follow/results/compact-results.json.gz" --base-run "$follow/visual/inputs/native-runs/base"
```

Run from the full MemeVLM project directory with Python 3.9 or newer. The scorer uses the standard library. The source question table and the answer key remain separate from model inference.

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

This command reproduces the historical full-image comparison for the selected six adapters. Its 816 questions come from 134 test images outside the pilot. Mixed training averages 55.15% across seeds, native training averages 72.47%, and the paired image-bootstrap gain is +17.32 percentage points [14.66, 20.07]. The four-type macro averages are 46.58% and 70.29%. The optionally imported frozen-base row is available in the JSON under `orders.original.conditions.correct.per_run.base`.

After running the visual conditions, use the frozen manifest produced by `prepare_visual.py` and the output root used by `run_visual.py`. In the example below, `manifest` is the path to the prepared test manifest and `runs` contains `test/{arm}-{seed}/{condition}/{order}/`.

```sh
python3 "$follow/visual/score_visual.py" \
  --native "$frozen/native" --manifest "$manifest" --runs "$runs" \
  --archive "$follow/results/compact-results.json.gz" \
  --conditions correct wrong none --orders original \
  --output "$work/visual.json" --table "$work/visual.md"
```

- Supply `--archive` when the selected, historical adapter weights were recovered. This explicitly selects the stored full-image/original-order predictions. For retrained adapters, omit `--archive` and run all conditions using those same weights. The scorer rejects mixed steps or adapter fingerprints across views.
- For the priority comparison only, use `--conditions correct wrong`; `gain_correct_minus_wrong` and its paired confidence interval use those two conditions. You can add `none` once its complete ledgers are available.
- Add `--orders original permuted` after running both orderings. The scorer maps displayed letters back to native option identity, reports both tables and counts semantic agreement among predictions valid in both orders.
- Add `--include-base` to include the frozen base under every requested condition; `--base-run` optionally provides its historical correct/original run when also using `--archive`. The frozen base contributes no fitted seeds to the native-minus-mixed effect.
- For a complete cohort at one fitted seed, pass `--seeds 42`. For paired adapters on the full prepared development cohort, use the development input/answer directory and manifest, omit `--archive` and select the seeds actually evaluated. Incomplete ledgers are rejected.
- Every completed run uses the identical question set. Invalid outputs count as incorrect and remain in the denominator. Accuracy and four-type macro accuracy are reported per arm and seed. The primary effect is the original-order native-minus-mixed gain on correct images minus this gain on wrong images. No-image contrasts and permuted ordering provide additional diagnostics. All paired contrasts resample original images with replacement 10,000 times, keeping all associated questions, conditions and seeds together. Intervals condition on the recovered fitted seeds and the frozen swap map. The JSON stores fractions and the Markdown table uses percentages and percentage points.

Run the scoring regression checks with `python3 -B -m unittest discover -s "$follow/visual" -p test_visual_scoring.py`.
