# MemeBench reference coverage

## Replay the held-out human ratings

From `repro/chinese/`, run `python3 replay_human_ratings.py` to reproduce Figure 6 and the agreement between each reviewer and the automated judge in Table 4. The script uses the bundled ratings, Python's standard library and the original family bootstrap. It runs offline.

Pass `--output human-replay.json` to save estimates, intervals, comparisons and a post-hoc image versus OCR contrast limited to pairs in which both generations finished. The report's `plot_reference_human_coverage.py` accepts this JSON via `--summary`.

`review-answers.csv` identifies 240 held-out answers by anonymous family (40 total), frozen model (two) and input condition (three). It also records OCR availability, each reviewer's direct-hint flag, the original 20-answer test subset and whether each output was truncated.

`review-items.csv` contains both reviewers' original verdicts on 2,952 checklist items. The frozen and replay judge columns give the valid automated verdicts and leave unscored items blank. The sensitivity analysis applies the 62 proposed changes in `sensitivity_override`. The four checklist dimensions are visual (V), identity (I), knowledge (K) and reasoning (R).

Coverage is the fraction of checklist items marked `covered` for a given answer and dimension. Items marked `uncertain` remain in the denominator. For each effect, the estimator pairs conditions within a family, gives each family equal weight and draws 10,000 paired bootstrap samples with seed 6000.

The image versus OCR comparison uses the 35 families with OCR. The hint comparison uses all 40 families, or 27 after excluding families either reviewer flagged for a direct hint. The script also checks the AI-assisted sensitivity estimates and both rater agreement counts against `human-audit-aggregate.json`.

The public files contain categorical judgments and study metadata. To regenerate them from the full project and the returned forms, run `python3 export_rows.py --project PATH_TO_PROJECT --ratings PATH_TO_RETURNED_FORMS --out OUTPUT_DIR`. The exporter verifies the SHA-256 of the explanations and materials sheets from each reviewer (four sheets). A new round of ratings or qualitative adjudication requires the original review packets and free-text evidence.

## Re-score archived judge outputs

Install the [CPU dependencies](../../README.md#set-up) and start at the project root. Both scoring rules use the same judge outputs. To produce those outputs yourself, follow the [frozen preparation and inference procedure](../../docs/reproduce.md), then set `PREPARED="$PWD/local/prepared"` and `RUNS="$PWD/local/runs"`. If you have the original handoff, point those variables at its frozen preparation and sealed judge ledger. The hashes below identify the two aggregates from that ledger.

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

This audit uses the private review packets and both reviewers' returned forms. It covers development judgments, checks on the review materials and the reviewers' independent choices. Set `REVIEW_HANDOFF` to the directory containing the packets and `coordinator-only/` keys. Set `RATINGS_DIR` to the directory containing the returned CSVs.

```sh
python3 repro/chinese/summarize_human_audit.py --handoff "$REVIEW_HANDOFF" \
  --reference-records "$PREPARED/reference_records.jsonl" --ratings "$RATINGS_DIR" \
  --output "$work/human-audit-summary.json"
```

The six files follow the pattern `R1-explanations-all.csv` (two reviewers, three packet types). If the suffix after the reviewer and packet names differs, pass it with `--rating-suffix`. For the AI-assisted sensitivity analysis, pass the separate QA CSV with `--qa`. Store the returned forms and their hashes with the private results.
