# Build the archived report

This is the ACL-format manuscript from the initial evaluation. The [repository README](../../../../README.md) covers the experiments in the final course paper.

From this directory, run the table generators with Python 3 and compile the paper with TeX Live or MacTeX.

```sh
python3 generate_report_tables.py ../../evidence/full-results.json
python3 write_coverage_results.py --aggregate ../../evidence/reference-study/coverage-test.json > coverage-results.tex
python3 write_coverage_results.py --replay --aggregate ../../evidence/reference-study/coverage-span-replay.json > coverage-replay-results.tex
latexmk -pdf -interaction=nonstopmode -halt-on-error -outdir=build report.tex
```

The output is `build/report.pdf`. LaTeX reads the [figures](../figures/) and [illustrations](../assets/) from their sibling directories. The [study protocol](protocol.json) records the training budget, evaluation cohorts and bootstrap procedure.
