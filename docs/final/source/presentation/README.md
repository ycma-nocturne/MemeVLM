# Rebuild the archived presentation

Run from `docs/final` with Node.js 24. The generator imports `@oai/artifact-tool` from the Codex artifact runtime and `jszip`. The [archive README](../../README.md#build-the-presentation) shows how to make both packages available to Node.

```sh
work=$(mktemp -d)
node source/presentation/build.mjs evidence/full-results.json evidence/pilot \
  "$work/Final_Presentation.pptx" "$work/previews"
```

The build writes an editable PowerPoint file, a speaker guide and PNG previews. To change the narration, edit `speaker-plan.json`. The human-audit appendix reads the published aggregates in `human-audit-public.json`. The Fitness Watch slide uses the two pilot records for the edited image. Both models identified the cue. Only the adapter chose the correct relation.

## Image provenance

The team rendered Cloud Backup, Fitness Watch and Role Reversal in `assets/`. The memory contrast in the opening, the sarcasm and spiky-cactus examples, and the natural-meme icon in the evaluation diagram are original schematics that illustrate the tasks. The report describes the experimental inputs used for scoring. The slide notes cite the benchmarks.
