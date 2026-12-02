# English synthetic meme corpus

The corpus contains 240 English scenarios written with generative AI for this project. Each family has its own setup and readings. The eight mechanisms are literal interpretation, automation errors, understatement, role reversal, tradeoffs, misplaced priorities, timing, and context mismatch. Four layouts show the scenarios as comics, status screens, chats, or posters. The renderer draws the graphics and uses the bundled DejaVu fonts under [their license](source/fonts/LICENSE_DEJAVU).

| Split | Families | PNGs | Explanation rows | Paired rows |
|---|---:|---:|---:|---:|
| Train | 168 | 504 | 168 | 504 |
| Validation | 40 | 120 | 40 | 120 |
| Test | 32 | 96 | 32 | 96 |

Each family has one original, one target edit that changes the outcome and its interpretation, and one sham edit that changes a corner mark. The renderer checks that each edit stays inside its designated region. Every mechanism contributes 21 train, 5 validation, and 4 test families. All variants of a family share one split. Captions and images were created for this corpus. The English corpus uses zero benchmark and Chinese-pilot assets.

The split files are line-delimited JSON. Each row has a dataset-root-relative image path, image hash, prompt and answer. The paired answer is a JSON string with `cue`, `relation`, and `explanation`. The family references used for paired evaluation are in `pairs.jsonl`. Use the train and validation files for fine-tuning. Reserve the test file for held-out scoring.

The task relies on visual text and simple pictograms. The held-out set measures transfer to new scenarios under the same renderer and rubric. The original project benchmark measures a separate scope.

## Reproduce

From this directory, render the 240 scenes in [scenes.txt](source/scenes.txt) and check the generated manifests against the recorded experiment:

```sh
python -m pip install Pillow==13.0.0
python source/render.py
python source/render.py --check
shasum -a 256 -c source/manifests.sha256
```

The released PNGs were rendered with Pillow 13.0.0, FreeType 2.14.3, and zlib reported as 1.3.1.zlib-ng. The check regenerates the manifests and pixels and compares the PNG files byte for byte. Font rasterization and PNG compression can vary with native library builds. The four frozen manifest hashes also bind the PNG digest for every stimulus.
