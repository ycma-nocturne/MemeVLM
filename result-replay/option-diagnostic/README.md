# Refit the option-only baselines

How often can a rule find the correct MemeQA answer just from the way the options are written? From this directory, run the two commands with Python 3.9+ and the standard library. They fit an eight-feature ranker and score it alongside a shortest-option rule. Both use the bundled annotations and run offline without images or model weights.

```sh
python3 -B replay_options.py
python3 -B replay_options.py --json
```

The ranker trains on the four answer options and correct letter for each of the 256 native questions used to train the real-data adapter. It scores 816 held-out questions across 134 non-pilot images. Test labels enter only at scoring time.

Choosing the shortest option after trimming whitespace gets 437/816 correct (53.55%). The fitted ranker gets 498/816 (61.03%). Both break ties by choosing the first tied option in display order. The JSON output includes scores by question type and the fitted weights.

`replay_options.py` imports the original implementation from `diagnostics/native_option_audit.py` in the neighboring directory. It normalizes features within each question and fits a regularized ranker using length, word count, capitalization, digits and punctuation. These post-hoc rules measure how much the wording of the options predicts the answer. The frozen VLM predictions on the same images provide a separate comparison.

The script reads test data from `training/gpu/followup/visual/inputs/test` in the public checkout or course package. If you are working from the original team archive, point `--test` to `team-handoffs/MemeVLM-Full-2026-11-22/evidence/final-expansion/native` under the MemeVLM project root.

The training records retain the row order, case IDs, displayed options and semantic answers from the archived `prepared/real-train-questions.jsonl` and `prepared/real-train-gold.jsonl`. This subset uses the MemeQA annotations. [Pinned revision](https://github.com/npnkhoi/memeqa/tree/e48b332a02f7b25e08459dd7dcf69f19b430c621) · [MIT license](LICENSE-MemeQA.txt)

## Paired native-supervision gain by ranker outcome

Run this command from the same directory to compare adapter gains on questions the ranker gets right and questions it misses. It refits the ranker, joins its predictions to the six adapter runs in `../memeqa.csv` by native question ID, and checks that both inputs group questions by the same images. Pass `--json` for counts by seed and intervals for each arm and the paired difference. The same `--test` override works here.

```sh
python3 -B subgroup_gain.py
```

| Option-form ranker | Questions per seed | Contributing images | Matched accuracy | Native-supervised accuracy | Paired gain, pp (95% CI) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Correct | 498 | 119 | 866/1,494 (57.97%) | 1,111/1,494 (74.36%) | +16.40 [13.21, 19.65] |
| Incorrect | 318 | 113 | 484/954 (50.73%) | 663/954 (69.50%) | +18.76 [14.66, 23.09] |

Both arms answer the same questions at seeds 42, 43 and 44. Accuracy pools correct answers across those three equal-sized runs. An image can contribute questions to both groups.

Each of 10,000 bootstrap draws samples 134 images with replacement and keeps all questions and predictions from each sampled image. Within a draw, accuracies and gains use the question count for their group. Subtracting the gains within that same draw preserves their covariance. The percentile intervals use bootstrap seed 6000 and condition on the three fitted seeds.

Both groups gained accuracy. The gain was 2.36 pp larger on questions the ranker missed, with a 95% CI of −2.63 to +7.44 pp. The interval includes zero, so this retrospective comparison leaves the difference between groups unresolved. Group membership describes how this option-form ranker performed. Testing whether the adapters rely on image content requires an image intervention.
