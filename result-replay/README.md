# Reproduce the three primary comparisons

From the extracted code package, run the following from the directory containing this README. Python 3.9+ and the two included CSV files are sufficient. The command prints each arm's counts for training seeds 42, 43 and 44, its average accuracy, the paired difference and its 95% interval.

~~~sh
python3 replay.py
~~~

Use `python3 replay.py --json` for full-precision machine-readable results. The script locates its input files relative to itself.

| Evaluation | Candidate | Control | Difference (pp) | Paired 95% CI (pp) |
| --- | --- | --- | ---: | ---: |
| Authored edit families | Mixed corpus | Chinese replay | +35.42 | [21.88, 50.00] |
| Direct transfer to MemeQA | Mixed corpus | Chinese replay | +0.90 | [−1.18, 2.99] |
| Native MemeQA supervision | Native-data recipe | Matched mixed control | +17.32 | [14.66, 20.07] |

## Row definitions

- `authored.csv` contains one joint-correctness bit per model and variant (32 distinct families × original, edited and sham). A bit of one means the archived scorer accepted the structured output and both its cue and relation were correct. A family passes only if all three variants pass. Gold letters and cue polarity vary across examples.
- `memeqa.csv` contains one exact-choice correctness bit per model and question for all 816 questions from the 134 images outside the pilot. `image_group` is a local integer assigned in the frozen manifest's first-occurrence order. All questions derived from the same image share it. Invalid responses score zero. The CSVs omit images, questions, options, raw generations and human review text.
- The columns use the original run names. `bilingual` denotes the original English–Chinese mixed-corpus adapter and `chinese` its replay control. `real` and `baseline` are the native follow-up arms, both selected by native-development accuracy at effective batch 8 and rank 8. The original mixed arm and the matched follow-up control used different checkpoint-selection rules. `base` is the frozen 4B reference.
- The bootstrap resamples the 32 families or 134 original images with replacement. All three seeds and both arms share each draw. MemeQA accuracy weights questions equally. Each reported difference averages over the three fitted seeds. The intervals use 10,000 seeded draws (6000) and the original sorted-sample percentile indices.

## Provenance and scope

In the full project archive, the English outcome ledgers and the initial MemeQA predictions reside in the Final and Full handoffs dated 2026-11-22. The native training follow-up's stored choices are in `evidence/memeqa-real-followup-2026-11-25/results/compact-results.json.gz`. To independently rebuild the two CSVs from that complete archive (including its git checkout, corpus and response ledgers), use Python 3.12, Pillow and Git:

~~~sh
python3.12 -B export_rows.py /path/to/MemeVLM /path/to/empty-output-directory
~~~

The offline replay begins at item-level correctness and tests the numerical aggregation. Re-scoring raw generations requires the underlying source material. In particular, running the full-image OCR rule requires the original authored PNGs and English Tesseract; fitting the option-form diagnostic requires the 256 native training questions and the evaluation options. The [standalone option-only diagnostic](option-diagnostic/README.md) refits the original ranker and reproduces 498/816 using the included records. The [diagnostic scripts and archived outputs](diagnostics/README.txt) reproduce the OCR, option-form and pilot order checks against the full project. The three primary comparisons can be recalculated without those additional inputs or GPU access.
