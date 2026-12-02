# Archived course report, proposal and talk

This archive records the controlled-edit study and its first MemeQA evaluation. For the experiments in the final course submission, start with the [repository README](../../README.md). The [MemeQA follow-up](../../training/gpu/followup/README.md) covers training on real memes and the separate confirmation cohort.

| Archived material | Editable source |
| --- | --- |
| [Report](Final_Report.pdf) | [LaTeX](source/report/) |
| [Proposal](Proposal.pdf) | [LaTeX](source/proposal/) |
| [Presentation](Final_Presentation.pptx) | [PowerPoint generator](source/presentation/) and [speaker guide](Speaker_Guide.md) |

The plots use the [aggregate results](evidence/). The team rendered the controlled examples and drew the schematics used in the slides. The report and slide notes identify the original benchmarks. [Figure sources](source/figures/)

## Build the PDFs

From this directory, compile the archived report and proposal with TeX Live or MacTeX.

```sh
(cd source/report && latexmk -pdf -interaction=nonstopmode -halt-on-error -outdir=build report.tex)
(cd source/proposal && latexmk -pdf -interaction=nonstopmode -halt-on-error -outdir=build proposal.tex)
```

The report tables draw from the [training and evaluation results](evidence/full-results.json). To edit a diagram, open its [figure source](source/figures/).

## Build the presentation

The deck uses Node.js 24, `@oai/artifact-tool` 2.8.188 and `jszip` 3.10.1. Set `NODE_MODULES_DIR` to the directory containing those packages. Run the following commands here to build into a fresh directory.

```sh
ln -s "$NODE_MODULES_DIR" node_modules
work=$(mktemp -d)
node source/presentation/build.mjs evidence/full-results.json evidence/pilot \
  "$work/Final_Presentation.pptx" "$work/previews"
```

The generator writes the PowerPoint and speaker guide there. Text, tables, chart data and notes remain editable in PowerPoint.

To rerun the models, see the [experiment commands](../../README.md#reproduce) for the required evaluation inputs and how to obtain them.
