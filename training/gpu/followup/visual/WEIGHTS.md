# Checkpoints for the visual-input comparison

The image controls compare two adapters at each of three seeds (42, 43 and 44). Both the baseline and native-data recipes used effective batch size 8, rank 8 and peak learning rate `1e-4`. The batch-4, rank-8 checkpoint in the last row is for the separate demo. All seven checkpoints use `Qwen/Qwen3-VL-4B-Instruct` at revision `ebb281ec70b05090aa6165b016eac8ec08e71b17`.

| Arm | Seed | Selected step | SHA-256 of adapter_model.safetensors |
| --- | ---: | ---: | --- |
| baseline | 42 | 75 | `ea08bb7b91f93acb1357c93d1e7da07dcb97497728cf864cfd7d200360e1281a` |
| baseline | 43 | 25 | `5e0a87f59514e642b184a430b26bdd1f4b211e7a30675feab73ef56768e8b799` |
| baseline | 44 | 50 | `88cb7c8b1cc195362ad7b1e6edd2806d8462f985a0ea76aed5dbd7cb9e0c0d20` |
| real | 42 | 97 | `1d880a5e0d2a414d3641864c4ee6805b21e99ab0eb18134632901d3c226a6e23` |
| real | 43 | 75 | `ef19191b0a802bec023d74300327aa392101f269b831dddb9cc617f134bd019b` |
| real | 44 | 97 | `c64bc8beb7c011c3593dd41a5011fcb1fe5a6436760cf24a36f998b9183bec85` |
| batch4 (demo) | 42 | 193 | `05b5d9173e9137a6c3b1e80b15f05477b26b76d85db92400e87e33385880b453` |

## Recover on the original SuperPOD account

Use Slurm accounting to find the working directory and submission command for the November 25 jobs. Job 812860 ran the matched comparison, 812892 ran the ablations and 812942 ran confirmation.

```sh
sacct -X -j 812860,812892,812942 -n -P -o JobID,State,WorkDir%200,SubmitLine%400
```

The first two arguments to `packed.sbatch` identify the experiment root and follow-up directory. Look for the frozen base under `<experiment-root>/model`. From the follow-up directory, the six matched checkpoints are at `runs/<arm>-<seed>/trainer/checkpoint-<step>/`, and the demo is at `ablations/runs/batch4-42/trainer/checkpoint-193/`.

If the Slurm records have expired, the pilot adapter's archived `base_model_name_or_path` identifies the older experiment's storage area. Search that area for `runs/baseline-42/trainer/checkpoint-75` and verify the November 25 files on disk.

Set `RUN_DIR` to the follow-up directory and `RECEIPTS` to the directory that contains the archived `results/` and `ablations/`. The script checks the weights and configuration for every checkpoint, lists all missing files and mismatches, and requires Python 3.11 or newer.

```sh
python3 - "$RUN_DIR" "$RECEIPTS" <<'PY'
from hashlib import file_digest
import gzip
import json
from pathlib import Path
import sys

run, receipts = map(Path, sys.argv[1:])
primary = json.loads((receipts / "results/selection.json").read_text())["checkpoints"]
with gzip.open(receipts / "ablations/compact-results.json.gz", "rt") as source:
    demo = json.load(source)["selection"]["checkpoints"]["batch4"]["42"]
entries = [(run, arm, seed, primary[arm][seed])
           for arm in ("baseline", "real") for seed in ("42", "43", "44")]
entries.append((run / "ablations", "batch4", "42", demo))
missing = False
for root, arm, seed, receipt in entries:
    checkpoint = root / "runs" / f"{arm}-{seed}" / "trainer" / f"checkpoint-{receipt['step']}"
    for filename, expected in receipt["adapter"].items():
        path = checkpoint / filename
        if path.is_file():
            with path.open("rb") as stream:
                actual = file_digest(stream, "sha256").hexdigest()
            status = "OK" if actual == expected else "MISMATCH"
        else:
            status = "MISSING"
        missing |= status != "OK"
        print(status, arm, seed, path)
sys.exit(int(missing))
PY
```

## If a historical adapter is unavailable

Start in a fresh run directory. Follow [data preparation](../data.md) to rebuild the two 770-row training exports and the 96 native development questions. On a CUDA node, run the archived `train.sbatch` tasks 0 to 5 for `baseline` and `real`. Each arm trains at seeds 42, 43 and 44 for one 97-step epoch on the original 291-step schedule and generates development answers at steps 25, 50, 75 and 97.

Run `select.py --stage data --work "$RUN_DIR"` on those outputs. Use the selected steps and weight and configuration hashes in `data-dev-comparison.json` for every image condition. Regenerate the correct-image answers with these same adapters and keep the new scores alongside the historical comparison as a separate reproduction.

For the demo, task 0 of `ablations/lane.sh` trains and evaluates `batch4-42` in phase `dev`. Compare steps 50, 100, 150 and 193 on the same 96 development questions. Select the highest accuracy, take the earlier step on a tie, and record the selected step and both file hashes with the new outputs.

## Recovery status, November 30

The November 30 search of the local project, consolidation copy and temporary project archives recovered the early English pilot adapter, SHA-256 `f47f9eabe1c9c04a62e90c9f5de5a8b6fa8fd712251cbc10838a805b7c84e88d`. The seven selected adapters were absent, as was the pinned 4B base in the local Hugging Face cache. The machine performing the check had no mounted SuperPOD filesystem or CUDA allocation. DNS resolution for `superpod.ust.hk` failed before SSH authentication, so the original cluster checkpoints and live inference remained unverified at that date.
