# Data preparation

The comparison uses the original 770-row bilingual export as its control. The real-meme arm replaces eight complete English synthetic families in each of the eight mechanisms with 256 native MemeQA questions on 256 images. Both arms retain all 98 original Chinese examples and share the exact 193-row training validation set.

| Input | Rows | Images | Groups |
| --- | ---: | ---: | ---: |
| Control training | 770 | 602 | 193 |
| Real-meme training | 770 | 666 | 385 |
| Common training validation | 193 | 153 | 49 |
| Native checkpoint development | 96 | 96 | 96 |

The retained official questions have one verified answer and four distinct nonempty options. Sampling uses one question per image and favors underrepresented question types. Option positions are balanced at 64 per letter for real training and 24 per letter for native development. The source wording and correct option text are preserved.

The filter protects all 190 official MemeQA test images, all 190 official development images during training selection, and 105 image paths used in the original MemeBench study. The prepared receipt records exact decoded RGB and perceptual hash checks, including selected crops and mirrors. The filter removed two candidate training images. Semantic template matches and major edits can evade these comparisons.

## Rebuild

Use Python 3.12 with Pillow 13.0.0 and NumPy 2.5.4. Run from this directory. Supply the original image archives named `semeval-training.zip`, `semeval-dev.zip` and `semeval-test.zip`. Use the pinned MemeQA test annotation only to identify protected images.

```sh
python -B prepare_data.py \
  --project ../.. \
  --archives /path/to/semeval-archives \
  --memeqa-test /path/to/memeqa-test.json \
  --output /path/to/new-prepared
```

For the held-out confirmation set, run from the same directory:

```sh
python -B confirmation/prepare_holdout.py \
  --project ../.. \
  --archives /path/to/semeval-archives \
  --memeqa-test /path/to/memeqa-test.json \
  --output /path/to/new-confirmation
```

The commands default to the MemeVLM project root when `--project` is omitted. Rebuilt receipts record the hashes of the current preparation scripts and the selection receipt used for confirmation.

The builder validates source hashes before writing and checks the LlamaFactory exports after writing. `prepared/selection-receipt.json` records the samples, rejections and source revisions. `prepared/native-dev/` contains the native inference inputs, separate answer key and image hashes.

MemeQA annotations are at revision `e48b332a02f7b25e08459dd7dcf69f19b430c621` in the MIT-licensed annotation repository. SemEval images are at revision `796b32fa76b7a5814a48d1870d163058e81e4ce1`. The SemEval source states general research use. Keep the prepared images in private research storage and obtain the original archives from their source.

[MemeQA paper](https://aclanthology.org/2025.acl-long.927/) · [Pinned annotations](https://github.com/npnkhoi/memeqa/tree/e48b332a02f7b25e08459dd7dcf69f19b430c621/data/none_minus) · [SemEval data and terms](https://github.com/di-dimitrov/SEMEVAL-2021-task6-corpus#licensing)
