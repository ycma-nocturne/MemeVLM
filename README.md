# MemeVLM

This implementation accompanies the course report, *Does AI Get the Punchline?*.
It covers controlled edits, frozen-model diagnostics and follow-up training on MemeQA.
[Original experiment implementation](https://github.com/ycma-nocturne/MemeVLM/tree/c49f2ffeeb35b1673871c90e390d03ded8c9e948)

## Start with the reported results

Clone the repository, or extract the course code ZIP and open its `MemeVLM/` directory.

```sh
git clone https://github.com/ycma-nocturne/MemeVLM.git
cd MemeVLM
```

Run the following five commands from the project root with Python 3.12. They use only the standard library and work offline. The scripts reconstruct the three headline comparisons, refit the option-only rule, compare gains on questions the rule gets right and wrong, display the archived Figure 5 answers, and reconstruct Figure 6 and Table 4 from anonymous item ratings.

```sh
python3 result-replay/replay.py
python3 result-replay/option-diagnostic/replay_options.py
python3 result-replay/option-diagnostic/subgroup_gain.py
python3 training/gpu/eval/memeqa/demo.py replay
python3 repro/chinese/replay_human_ratings.py
```

[Row definitions, intervals and diagnostic scripts](result-replay/README.md) · [Paired image controls and GPU instructions](training/gpu/followup/visual/README.md) · [Selected weights and recovery](training/gpu/followup/visual/WEIGHTS.md)

For live inference, use the pinned base and CUDA environment with the [selected adapter](training/gpu/followup/visual/WEIGHTS.md). Running the two published examples requires the prepared image for `727_image_batch_2.png` (the Overleaf source package includes this exact JPEG at `source/assets/memeqa-727-turkey.jpg`). A custom question accepts another image and four options.

```sh
python3 training/gpu/eval/memeqa/demo.py predict --model "$MODEL" --adapter "$ADAPTER" --image "$TURKEY_IMAGE"
python3 training/gpu/eval/memeqa/demo.py predict --model "$MODEL" --image "$IMAGE" \
  --question "$QUESTION" --options "$A" "$B" "$C" "$D"
```

The image-control workflow includes frozen dev and test inputs, archived normal-image predictions and a scorer. New mismatched-image and no-image scores require model inference. The annotation records use the [MemeQA license](training/gpu/followup/visual/LICENSE-MemeQA.txt).

## MemeQA follow-up

On the fixed official test cohort of 816 questions across 134 images, replacing 256 authored training records with real-meme questions from the official training split raised mean accuracy from 55.15% to 72.47%. The paired gain was **17.32 percentage points** (95% image-bootstrap CI [14.66, 20.07]). The comparison fixes the training row count and evaluates adaptation within MemeQA.

The final recipe uses real-meme training data, peak LR `1e-4`, effective batch 4 and LoRA rank 8, alpha 16. On a separate confirmation cohort of 433 questions across 77 previously unused official development images, batch 4 at rank 8 improved accuracy from 78.29% to 80.68% (+2.39 pp, 95% CI [0.61, 4.26]). The batch-4 rank-16 combination reached 82.06% (+1.39 pp over batch 4 at rank 8, 95% CI [−0.23, 3.15]) with twice the adapter parameters.

[Follow-up protocol, ablations and reproduction](training/gpu/followup/README.md)

## Set up

Install the dependencies for the additional CPU analysis tools from the project root.

```sh
python3.12 -m venv .venv
. .venv/bin/activate
python -m pip install -r code/requirements-analysis.txt
export PYTHONPATH="$PWD/code"
python -m meme_study.reference_cli --help
```

For training and GPU inference use the [pinned CUDA environment](training/gpu/README.md).
Use separate Qwen and InternVL environments for the frozen-model experiments.

## Data sources

| Source | Role |
| --- | --- |
| [Project-rendered English meme families](training/bilingual/README.md) | 240 original/target/sham families. Split by family into 168 train, 40 validation and 32 test. The training families supply 672 supervision rows. |
| Shared Chinese corpus and [MemeXGen](https://arxiv.org/abs/2602.02510) | 98 train and 33 validation rows from project renderings and adapted examples. Three examples are adapted across the two splits. The mixed recipe has 770 distinct training rows, including the shared 98. Replay repeats those 98 to 770 row exposures per epoch. Both recipes use the same 193 validation rows. |
| [MemeQA](https://aclanthology.org/2025.acl-long.927/) and [SemEval-2021 Task 6 images](https://github.com/di-dimitrov/SEMEVAL-2021-task6-corpus) | Native exact-choice evaluation. The primary None− subset contains 816 questions on 134 images after excluding all 32 pilot images. The follow-up uses separate official train and development images. [Pinned downloads and checksums](training/gpu/eval/memeqa/README.md#prepare-the-inputs). |
| [MemeBench](https://arxiv.org/abs/2607.27798) | Frozen-model evaluation with 60 originals (20 dev, 40 test) and 15 project-created edit triples (5 dev, 10 test). [Dataset revision and input preparation](docs/reproduce.md). |
| [MER-Bench](https://aclanthology.org/2026.emnlp-main.940/) | Related work and presentation examples. |

The Chinese meme renderer resizes Twemoji icons and places them alongside the authored captions. The graphics are by Twitter, Inc. and other contributors. [Twemoji source at the pinned revision](https://github.com/jdecked/twemoji/tree/50c7abfe6813680455781862f7b34305cd1eb9f5) · [CC BY 4.0 graphics license](training/source/twemoji/LICENSE-GRAPHICS)

## Reproduce

1. **Train and evaluate the MemeQA follow-up.** Use the [real-meme recipe, learning-rate comparison, ablations and confirmation workflow](training/gpu/followup/README.md).
2. **Train and compare the initial 4B recipes.** Follow [expanded training and evaluation](training/gpu/expansion/README.md). Rebuild the corpus with the [input restoration commands](training/gpu/README.md#export-training-data) and stage the pinned model snapshot in a separate work directory. Prepare the replay control, train the paired seeds 42, 43 and 44, and select the checkpoint by validation loss at steps 97, 194 and 291. Use the seed-42 mixed predictions and matching receipts packaged in `training/gpu/expansion/records/` for the recorded comparison. Score synthetic triples and MemeQA with the pinned inputs and aggregate the seven model arms.
3. **Reproduce the frozen-model study.** Follow [MemeBench preparation and inference](docs/reproduce.md) to produce explanations and score the edit task. Follow [frozen judge scoring and citation replay](repro/chinese/README.md) to apply the two rule versions to the same recorded judge outputs.
4. **Reproduce the human audit.** Run the [standard-library replay](repro/chinese/README.md) from the supplied anonymous item ratings and validity flags. The original team ratings and the AI-assisted sensitivity overlay have separate inputs.

The release includes the authored scenario definitions and renderers, pinned manifests, evaluation keys and primary comparison rows. The restoration commands retrieve the upstream image files and verify their hashes. GPU training additionally requires the pinned model snapshot and CUDA environment.

## Result files

- MemeQA follow-up [development](training/gpu/followup/results/development.json), [data comparison](training/gpu/followup/results/data-test.json), [ablations](training/gpu/followup/results/ablation.json) and [confirmation](training/gpu/followup/results/confirmation.json)
- [4B accuracy, per-seed values and paired intervals](results/full-results.json)
- [Training and validation losses](results/training-loss/curves.csv)
- [MemeBench edit diagnostic](results/reference-study/rq3.json)
- [Frozen scoring](results/reference-study/coverage-test.json), [citation replay](results/reference-study/coverage-span-replay.json) and [human audit](results/reference-study/human-audit-aggregate.json)

The combined course ZIP also contains `MemeVLM-Final-Report.pdf`. The
[public editable manuscripts and presentation](https://github.com/ycma-nocturne/MemeVLM/tree/c49f2ffeeb35b1673871c90e390d03ded8c9e948/docs/final) provide the initial figure and document sources.
