# MemeVLM

Does a vision-language model notice when an edit changes a meme's meaning? In *Does AI Get the Punchline?*, we compare how Qwen3-VL reads the original meme, an edit that changes the answer, and a control edit that preserves it. We also test whether training on those edits helps the model answer questions about real memes.

## Quickstart

With Python 3.12, you can reproduce the paper's main numbers on a CPU using the standard library. Clone the repository or open the `MemeVLM/` directory in the course code ZIP.

```sh
git clone https://github.com/ycma-nocturne/MemeVLM.git
cd MemeVLM
```

Run the first command for the main results. The next two test how far the answer options alone can predict the correct choice, then split the model's gains by whether that rule was right. The last two replay Figure 5 and reconstruct Figure 6 and Table 4 from anonymous ratings. All five run offline.

```sh
python3 result-replay/replay.py
python3 result-replay/option-diagnostic/replay_options.py
python3 result-replay/option-diagnostic/subgroup_gain.py
python3 training/gpu/eval/memeqa/demo.py replay
python3 repro/chinese/replay_human_ratings.py
```

### What you should see

The first command prints the following differences in percentage points, averaged over three training seeds. For the authored memes, a family passes when the model gets both the cue and the relation right on all three versions. MemeQA scores each question by exact choice.

| Evaluation | Training comparison | Difference | Paired 95% CI |
| --- | --- | ---: | ---: |
| 32 authored meme families | Mixed English and Chinese training vs. Chinese replay | +35.42 | [21.88, 50.00] |
| 816 MemeQA questions, direct transfer | Same two adapters | +0.90 | [−1.18, 2.99] |
| Same 816 questions, trained with MemeQA examples | Native MemeQA supervision vs. matched mixed-data control | +17.32 | [14.66, 20.07] |

The direct-transfer interval includes zero. Replacing 256 authored training rows with official MemeQA training questions raised accuracy from 55.15% to 72.47% on the same 134 test images. [Scoring rules, per-seed counts and confidence intervals](result-replay/README.md)

## Set up

The commands below install the additional CPU analysis tools. Run them from the project root.

```sh
python3.12 -m venv .venv
. .venv/bin/activate
python -m pip install -r code/requirements-analysis.txt
export PYTHONPATH="$PWD/code"
python -m meme_study.reference_cli --help
```

For LoRA training and live inference, use the [pinned CUDA environment](training/gpu/README.md). The frozen-model study uses separate environments for Qwen and InternVL.

## Reproduce

| To reproduce | Start here |
| --- | --- |
| The 4B mixed and replay adapters | [Restore the training images](training/gpu/README.md#export-training-data), then [train and evaluate the seven model arms](training/gpu/expansion/README.md). |
| The effect of training on MemeQA | [MemeQA training, learning rates, batch size and rank](training/gpu/followup/README.md) |
| Frozen-model explanations and edits | [Prepare MemeBench and run inference](docs/reproduce.md), then [compare two scoring rules](repro/chinese/README.md) on the same judge outputs. |
| Agreement between human reviewers | [Recompute the audit](repro/chinese/README.md) from anonymous item ratings and validity flags. The AI-assisted sensitivity analysis has its own inputs. |

For 4B training, stage the pinned model in a separate work directory. For seeds 42, 43 and 44, validation loss selects among steps 97, 194 and 291. The saved seed-42 mixed predictions and run records are in `training/gpu/expansion/records/`. Input preparation restores the original images and verifies their hashes. The repository supplies the scenarios, renderers, split manifests, answer keys and per-item scores.

In a separate MemeQA confirmation experiment (433 questions from 77 held-out development images), reducing the effective batch size from 8 to 4 raised accuracy from 78.29% to 80.68% (+2.39 points, 95% CI [0.61, 4.26]). At batch 4, increasing the rank from 8 to 16 doubled the trainable parameters and brought accuracy to 82.06% (+1.39 points, 95% CI [−0.23, 3.15]). The selected recipe uses batch 4, rank 8, alpha 16 and a peak learning rate of `1e-4`.

### Run the Figure 5 examples on a GPU

Set `$MODEL` to the pinned base and `$ADAPTER` to the [selected checkpoint](training/gpu/followup/visual/WEIGHTS.md). For the two published questions, set `$TURKEY_IMAGE` to the prepared image for `727_image_batch_2.png`. The Overleaf source package includes this JPEG at `source/assets/memeqa-727-turkey.jpg`. The second command takes your own image, question and four choices.

```sh
python3 training/gpu/eval/memeqa/demo.py predict --model "$MODEL" --adapter "$ADAPTER" --image "$TURKEY_IMAGE"
python3 training/gpu/eval/memeqa/demo.py predict --model "$MODEL" --image "$IMAGE" \
  --question "$QUESTION" --options "$A" "$B" "$C" "$D"
```

The [visual-input comparison](training/gpu/followup/visual/README.md) includes the fixed development and test inputs, saved predictions on the original images, and the scorer. To measure performance with mismatched images or with the images removed, run inference for those conditions. [MemeQA annotation license](training/gpu/followup/visual/LICENSE-MemeQA.txt)

## Data sources

| Source | How we use it |
| --- | --- |
| [Authored English memes](training/bilingual/README.md) | 240 families, each with an original, a target edit and a control edit. We split by family into 168 training, 40 validation and 32 test families. The training families yield 672 supervision rows. |
| Chinese training corpus and [MemeXGen](https://arxiv.org/abs/2602.02510) | 98 training and 33 validation examples, including three adapted from MemeXGen across the two splits. The mixed corpus uses 770 distinct training rows. The replay control repeats the 98 Chinese rows for 770 exposures per epoch. Both recipes use the same 193 validation rows. |
| [MemeQA](https://aclanthology.org/2025.acl-long.927/) and [SemEval-2021 Task 6 images](https://github.com/di-dimitrov/SEMEVAL-2021-task6-corpus) | The primary None− test cohort contains 816 questions on 134 images after excluding the 32 pilot images. Training and confirmation use separate official training and development images. [Downloads and checksums](training/gpu/eval/memeqa/README.md#prepare-the-inputs) |
| [MemeBench](https://arxiv.org/abs/2607.27798) | 60 originals (20 development, 40 test) and 15 edited triples (5 development, 10 test) for the frozen-model study. [Pinned revision and preparation](docs/reproduce.md) |
| [MER-Bench](https://aclanthology.org/2026.emnlp-main.940/) | Related work and presentation examples. |

The Chinese renderer resizes Twemoji icons and places them beside our captions. Twitter, Inc. and other contributors created the graphics. [Pinned Twemoji source](https://github.com/jdecked/twemoji/tree/50c7abfe6813680455781862f7b34305cd1eb9f5) · [CC BY 4.0 license](training/source/twemoji/LICENSE-GRAPHICS)

## Result files

- Initial 4B experiments. [Accuracy by seed and paired intervals](results/full-results.json), [training and validation loss](results/training-loss/curves.csv).
- MemeQA training. [Development](training/gpu/followup/results/development.json), [matched data comparison](training/gpu/followup/results/data-test.json), [ablations](training/gpu/followup/results/ablation.json), [confirmation](training/gpu/followup/results/confirmation.json).
- MemeBench. [Edit scores](results/reference-study/rq3.json), [frozen scores](results/reference-study/coverage-test.json), [citation replay](results/reference-study/coverage-span-replay.json), [human ratings summary](results/reference-study/human-audit-aggregate.json).

The combined course ZIP contains the final paper, `MemeVLM-Final-Report.pdf`. For earlier versions, see the [original implementation](https://github.com/ycma-nocturne/MemeVLM/tree/c49f2ffeeb35b1673871c90e390d03ded8c9e948), [archived manuscripts and slides](https://github.com/ycma-nocturne/MemeVLM/tree/c49f2ffeeb35b1673871c90e390d03ded8c9e948/docs/final), and [archive build instructions](https://github.com/ycma-nocturne/MemeVLM/blob/main/docs/final/README.md).
