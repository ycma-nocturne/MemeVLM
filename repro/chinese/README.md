# MemeBench reference coverage

## Replay the held-out human ratings

Run `python3 replay_human_ratings.py` from `repro/chinese/` to recompute Figure 6 and the human–judge agreement in Table 4. The program runs offline in the extracted course code package and uses Python's standard library and the project's original family bootstrap. Pass `--output human-replay.json` to export estimates, intervals, comparisons, and the post-hoc image–OCR contrast restricted to generations that both finished. The exported JSON also works as `--summary` for `plot_reference_human_coverage.py` in the report source package.

`review-answers.csv` assigns the 240 held-out answers to 40 anonymous families, two frozen models and three input conditions. The remaining columns mark OCR availability, each rater's direct-hint flag, membership in the original 20-answer test subset, and output truncation. `review-items.csv` records the two original verdicts for each of 2,952 checklist items. The frozen and replay judge columns contain valid automated verdicts; empty fields identify unscored items. The 62 proposed changes appear in `sensitivity_override` and enter the sensitivity analysis only. V, I, K and R denote visual, identity, knowledge and reasoning checklist items.

For each answer and dimension, coverage is the fraction of items marked `covered`; `uncertain` stays in the denominator. Effects pair input conditions within a family and weight families equally. The original estimator draws 10,000 paired family samples with seed 6000. The 35 families with OCR contribute to the image–OCR contrast, all 40 contribute to the hint contrast, and 27 remain after excluding either reviewer’s direct-hint flags. The script also verifies the AI-assisted sensitivity estimates and both rater agreement counts against `human-audit-aggregate.json`.

The release contains categorical judgments and study metadata. The export can be regenerated from the full project and original returned forms using `python3 export_rows.py --project PATH_TO_PROJECT --ratings PATH_TO_RETURNED_FORMS --out OUTPUT_DIR`. This exporter checks the SHA-256 of all four source sheets used here (explanations and materials from each rater). Re-administering the ratings or repeating the qualitative adjudication uses the original review packets and free-text evidence.

## Re-score archived judge outputs

Use the [CPU dependencies](../../README.md#set-up) and start in the extracted project root. To generate a new judge ledger, first follow the [frozen preparation and inference procedure](../../docs/reproduce.md), then set `PREPARED="$PWD/local/prepared"` and `RUNS="$PWD/local/runs"`. For the historical outputs, point those variables at the original frozen preparation and sealed judge ledger. The published hashes below apply to that original ledger.

```sh
work=$(mktemp -d)
cp -R code "$work/code"
export PYTHONPATH="$work/code"
patch -d "$work/code" -p1 < repro/chinese/numbered-span-judge.patch
python3 -m meme_study.reference_cli score --prepared "$PREPARED" --runs "$RUNS" \
  --allow-judge-json-fence --output "$work/frozen-scores"
python3 -m meme_study.reference_cli analyze --scores "$work/frozen-scores" \
  --seed 6000 --draws 10000 --output "$work/frozen-analysis"
python3 repro/chinese/sanitize_reference_coverage.py --scores "$work/frozen-scores" \
  --analysis "$work/frozen-analysis" --split test > "$work/coverage-test.json"

patch -d "$work/code" -p1 < repro/chinese/all-citations-replay.patch
python3 -m meme_study.reference_cli score --prepared "$PREPARED" --runs "$RUNS" \
  --allow-judge-json-fence --allow-all-positive-spans --output "$work/replay-scores"
python3 -m meme_study.reference_cli analyze --scores "$work/replay-scores" \
  --seed 6000 --draws 10000 --output "$work/replay-analysis"
python3 repro/chinese/sanitize_reference_coverage.py --scores "$work/replay-scores" \
  --analysis "$work/replay-analysis" --split test > "$work/coverage-span-replay.json"
shasum -a 256 "$work/coverage-test.json" "$work/coverage-span-replay.json"
```

| Aggregate | SHA-256 |
| --- | --- |
| `coverage-test.json` | `12452aa11fdaa169db970694767d2272df3b230cc0481775352ff77bf65e76eb` |
| `coverage-span-replay.json` | `225c019b30ea00260262435e56fdc158985bc6e0c5ba2ec77b4afaa7a3a566ad` |

## Re-audit the original forms

The original private review packets and two sets of returned ratings also support the full audit of development judgments, material checks and independent choices. Set `REVIEW_HANDOFF` to the directory with the packets and `coordinator-only/` keys, and `RATINGS_DIR` to the directory with the returned CSVs.

```sh
python3 repro/chinese/summarize_human_audit.py --handoff "$REVIEW_HANDOFF" \
  --reference-records "$PREPARED/reference_records.jsonl" --ratings "$RATINGS_DIR" \
  --output "$work/human-audit-summary.json"
```

The default CSV naming scheme is `R1-explanations-all.csv`, with both reviewers and all three packet types. Use `--rating-suffix` if your six files have a different suffix after the reviewer and packet names. Use `--qa` with the separate QA CSV for the AI-assisted sensitivity analysis. Keep the returned forms and their hashes with the private results.
