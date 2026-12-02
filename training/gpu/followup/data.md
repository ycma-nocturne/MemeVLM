# Data preparation

The control uses the original 770-row bilingual training set. The real-meme recipe replaces eight English families from each of the eight mechanisms with 256 MemeQA questions on 256 images. Both recipes keep all 98 Chinese training examples and use the same 193 validation records.

| Input | Rows | Images | Groups |
| --- | ---: | ---: | ---: |
| Control training | 770 | 602 | 193 |
| Real-meme training | 770 | 666 | 385 |
| Common training validation | 193 | 153 | 49 |
| Native checkpoint development | 96 | 96 | 96 |

Each selected question has one verified answer and four distinct, nonempty options. We sampled one question per image, giving preference to less common question types, and kept the original question and answer text. The correct option occurs 64 times at each letter in native training and 24 times at each letter in native development.

During training selection, we screened candidates against 190 official test images, 190 official development images and the 105 image paths in the original MemeBench study. Two candidate training images failed the overlap check. The selection record includes exact decoded RGB comparisons and perceptual hashes for whole images, selected crops and mirrors. Memes with major edits or a shared template can still pass this check.

## Rebuild

Follow [Prepare inputs](README.md#prepare-inputs) to rebuild the training exports, the native checkpoint-development set and the held-out confirmation cohort. The commands use Python 3.12, Pillow 13.0.0 and NumPy 2.5.4. Set `--project` to the restored checkout and supply the three pinned SemEval archives, `semeval-training.zip`, `semeval-dev.zip` and `semeval-test.zip`. The training and development annotations supply questions. The test annotation identifies images to protect from overlap.

The builder checks source hashes before writing and validates the LlamaFactory exports afterward. `prepared/selection-receipt.json` lists the sampled and rejected records and the source revisions. `prepared/native-dev/` holds the inference inputs, a separate answer key and image hashes. Confirmation reads the first stage's prepared output. Each new receipt records its preparation script's hash, and the confirmation receipt also identifies the selection receipt it used.

The MIT-licensed MemeQA annotations use revision `e48b332a02f7b25e08459dd7dcf69f19b430c621`. The SemEval images use revision `796b32fa76b7a5814a48d1870d163058e81e4ce1`. Obtain the original archives from SemEval and keep prepared images in private research storage under its general research terms.

[MemeQA paper](https://aclanthology.org/2025.acl-long.927/) · [Pinned annotations](https://github.com/npnkhoi/memeqa/tree/e48b332a02f7b25e08459dd7dcf69f19b430c621/data/none_minus) · [SemEval data and terms](https://github.com/di-dimitrov/SEMEVAL-2021-task6-corpus#licensing)
