# Refit the option-only baselines

From this directory in the extracted submission, run the following with Python 3.9+ and its standard library. The command refits the eight-feature ranker and scores both rules, using the frozen annotations in the same submission. No images, model weights, or network connection are needed.

```sh
python3 -B replay_options.py
python3 -B replay_options.py --json
```

The training set contains the four original displayed options and the correct letter for each of the 256 native questions used by the real-data adapter. The test cohort comprises 816 eligible official test questions on 134 non-pilot images. Gold test letters enter evaluation only. Always selecting the shortest stripped option yields 437/816 (53.55%). The fitted rule yields 498/816 (61.03%). A score tie selects the earliest displayed option. The JSON view includes per-type counts and fitted weights.

`replay_options.py` imports the published assessment implementation in the neighboring `diagnostics/native_option_audit.py`. It reuses its per-question normalization, length/word count, capitalization, digit and punctuation features, regularized fitting and native-order tie handling. These post-hoc baselines quantify answer-style signal. The frozen VLM's decisions about the same images can be compared separately.

The full project checkout stores the test files in `team-handoffs/MemeVLM-Full-2026-11-22/evidence/final-expansion/native` below the MemeVLM project root. Pass that path using `--test` when running from the checkout. The extracted code locates `training/gpu/followup/visual/inputs/test` under the code-package root automatically.

The bundled train records preserve the row order, native training case IDs, displayed options and semantic answers from the archived `prepared/real-train-questions.jsonl` and `prepared/real-train-gold.jsonl`. Annotation attribution and conditions accompany this subset. [MemeQA annotations, pinned revision](https://github.com/npnkhoi/memeqa/tree/e48b332a02f7b25e08459dd7dcf69f19b430c621) · [MIT license](LICENSE-MemeQA.txt)

## Paired native-supervision gain by ranker outcome

From this directory, run the command below to refit the ranker, split the test questions by its correctness, and join the subgroup labels to the six adapter runs in `../memeqa.csv` by native question ID. The program verifies that the image partitions agree in the two inputs. Pass `--json` to obtain counts for each seed and confidence intervals for both arm accuracies as well as their paired differences. The checkout accepts the same `--test` override as above.

```sh
python3 -B subgroup_gain.py
```

| Option-form ranker | Questions per seed | Contributing images | Matched accuracy | Native-supervised accuracy | Paired gain, pp (95% CI) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Correct | 498 | 119 | 866/1,494 (57.97%) | 1,111/1,494 (74.36%) | +16.40 [13.21, 19.65] |
| Incorrect | 318 | 113 | 484/954 (50.73%) | 663/954 (69.50%) | +18.76 [14.66, 23.09] |

Both arms use the same questions and seeds (42, 43, 44). Accuracy pools correct predictions across the three equal-sized seed runs. An image can contribute questions to both strata. Each of 10,000 bootstrap draws samples 134 images with replacement from the complete test set, preserving all questions and predictions from each sampled image. Arm accuracies and gains use their own stratum denominators in that draw. The two gains are subtracted within the same draw to preserve their covariance. Percentile intervals use bootstrap seed 6000 and condition on the three fitted seeds.

The gain on ranker-incorrect questions exceeds the gain on ranker-correct questions by 2.36 pp (95% CI −2.63 to +7.44). This retrospective comparison finds a positive gain in both strata and leaves the difference between the gains unresolved. It measures association with the correctness of this particular option-form baseline. Assessing whether the gain depends on image content requires an image intervention.
