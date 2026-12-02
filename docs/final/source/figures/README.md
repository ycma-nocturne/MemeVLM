# Rebuild the archived figures

Run `sh build.sh` from this directory to render the architecture, matched-training and evaluation diagrams. The script uses pdfLaTeX, PGF/TikZ, Latin Modern and Poppler. The plots below use Python 3 and Matplotlib.

```sh
python3 plot_training_diagnostics.py
python3 plot_memeqa_transitions.py
python3 plot_reference_rq3.py --summary ../../evidence/reference-study/rq3.json --out .
python3 plot_reference_coverage.py --analysis ../../evidence/reference-study/coverage-test.json --split test --out .

replay=$(mktemp -d)
python3 plot_reference_coverage.py --analysis ../../evidence/reference-study/coverage-span-replay.json --split test --out "$replay"
for format in pdf png svg; do
  mv "$replay/reference-coverage-test.$format" "reference-coverage-replay.$format"
done
rmdir "$replay"
```

| Plot | What it shows |
| --- | --- |
| [Training curves](../../evidence/training-loss/curves.csv) | The training panel smooths 1,746 loss values with a trailing ten-step mean. The validation panel shows the mean and sample standard deviation across seeds at each of three checkpoints. |
| [MemeQA transitions](memeqa-transitions.json) | Across 816 questions, counts where the mixed-corpus adapter answers correctly and the same-seed replay adapter misses, and where the reverse happens. |
| [MemeBench reference coverage](../../evidence/reference-study/) | Differences in reference coverage and their intervals, paired within meme families. |
