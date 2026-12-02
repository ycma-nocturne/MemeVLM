# English synthetic meme corpus

We used generative AI to write 240 English scenarios for this project. Each scenario has its own setup and two interpretations. The eight humor mechanisms are literal interpretation, automation errors, understatement, role reversal, tradeoffs, misplaced priorities, timing, and context mismatch. The renderer draws each scene as a comic, status screen, chat, or poster with the bundled DejaVu fonts. [Font license](source/fonts/LICENSE_DEJAVU)

| Split | Families | PNGs | Explanation rows | Paired rows |
|---|---:|---:|---:|---:|
| Train | 168 | 504 | 168 | 504 |
| Validation | 40 | 120 | 40 | 120 |
| Test | 32 | 96 | 32 | 96 |

A family contains three images. The target edit changes the original outcome and its interpretation. The sham edit changes a corner mark and keeps the original answer. The renderer checks that both edits stay within their designated regions. All three variants stay in the same split. Each mechanism contributes 21 training, five validation, and four test families.

Each line of a split file is a JSON record with an image path relative to the dataset root, an image hash, a prompt, and an answer. For paired questions, the answer is a JSON string with `cue`, `relation`, and `explanation`. The evaluator reads the family references from `pairs.jsonl`. Fine-tune on the training split, select checkpoints on validation, and score the held-out test families.

All English images and captions were created for this corpus. The test measures whether a model can interpret visible text and simple pictograms in new scenarios drawn with the same renderer and scored with the same rubric. The original benchmark and the Chinese pilot draw on their own source assets.

## Reproduce

From this directory, render [the 240 scenes](source/scenes.txt) and verify the result against the recorded manifests.

```sh
python -m pip install Pillow==13.0.0
python source/render.py
python source/render.py --check
shasum -a 256 -c source/manifests.sha256
```

We rendered the released PNGs with Pillow 13.0.0, FreeType 2.14.3, and zlib reported as 1.3.1.zlib-ng. The check regenerates the manifests and PNGs and compares their bytes with the files on disk. The four recorded manifest hashes cover every PNG through its digest. If the pixels or PNG bytes differ, check the native font rasterizer and compression library versions.
