# Build the proposal

To rebuild the original course proposal, run this command from this directory with TeX Live or MacTeX.

```sh
latexmk -pdf -interaction=nonstopmode -halt-on-error -outdir=build proposal.tex
```

The output is `build/proposal.pdf`. You can also read the [archived PDF](../../Proposal.pdf).
