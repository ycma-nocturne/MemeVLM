# Reproduce the three primary comparisons

Recompute the three accuracy differences below from the two bundled CSVs. Run this command in the directory containing this README with Python 3.9+. It prints the correct counts for each arm at seeds 42, 43 and 44, the mean accuracy across seeds, and the paired difference with its 95% interval.

~~~sh
python3 replay.py
~~~

Use `python3 replay.py --json` for full-precision results. The script finds both CSVs relative to its own location. Differences in the table are in percentage points (pp).

| Evaluation | Candidate | Control | Difference (pp) | Paired 95% CI (pp) |
| --- | --- | --- | ---: | ---: |
| Authored edit families | Mixed corpus | Chinese replay | +35.42 | [21.88, 50.00] |
| Direct transfer to MemeQA | Mixed corpus | Chinese replay | +0.90 | [−1.18, 2.99] |
| Native MemeQA supervision | Native-data recipe | Matched mixed control | +17.32 | [14.66, 20.07] |

## Row definitions

- `authored.csv` has three rows for each of 32 families (original, edited and sham). Each model earns a 1 on a variant when the archived scorer accepts its structured output and both the cue and the relation are correct. The family counts as correct only when the model passes all three variants. Gold letters and cue polarity vary by example.
- `memeqa.csv` records exact-choice correctness for each model on 816 questions from 134 images outside the pilot. Invalid responses score zero. Questions about the same image share an `image_group` integer, assigned when the image first appears in the frozen manifest. The CSVs omit images, questions, options, raw generations and human review text.
- `bilingual` is the original mixed English and Chinese adapter, `chinese` its replay control and `base` the frozen 4B model. The follow-up compares `real` and `baseline` at effective batch size 8 and rank 8. Both use the checkpoint with the highest native development accuracy. The original mixed arm used a different checkpoint-selection rule.
- Each bootstrap draw resamples 32 families or 134 images with replacement. Both arms and all three seeds use the same draw. MemeQA weights each question equally. The reported difference is the mean over the three fitted seeds. The interval uses 10,000 draws with seed 6000 and the original percentile indices in the sorted samples.

## Provenance and scope

To rebuild the CSVs, use the full project archive with its Git checkout, corpus and response ledgers. The Final and Full handoffs dated 2026-11-22 contain the English outcomes and initial MemeQA predictions. The native follow-up choices are in `evidence/memeqa-real-followup-2026-11-25/results/compact-results.json.gz`. Run the exporter with Python 3.12, Pillow and Git.

~~~sh
python3.12 -B export_rows.py /path/to/MemeVLM /path/to/empty-output-directory
~~~

The three primary comparisons run on CPU from item-level correctness. To repeat the checks on raw generations, use the [diagnostic scripts and archived outputs](diagnostics/README.txt) with the full project. The OCR check reads the original English images with English Tesseract. The option-form check uses the 256 native training questions and the evaluation options. The full archive also supports the pilot order check.

The [standalone option-only diagnostic](option-diagnostic/README.md) uses bundled records to refit the ranker and reproduce its score of 498/816.
