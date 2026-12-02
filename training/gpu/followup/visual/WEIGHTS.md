# Checkpoints for the visual-input comparison

The historical comparison uses the baseline and native-data adapters for seeds 42, 43 and 44. Both arms used effective batch size 8, rank 8 and peak learning rate `1e-4`. The batch-4, rank-8 adapter is the separate demonstration model. All seven run on `Qwen/Qwen3-VL-4B-Instruct`, revision `ebb281ec70b05090aa6165b016eac8ec08e71b17`.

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

The November 25 Slurm jobs for the matched comparison, ablations and confirmation were 812860, 812892 and 812942. On the cluster, retrieve the submitted command and the directory in which it ran.

```sh
sacct -X -j 812860,812892,812942 -n -P -o JobID,State,WorkDir%200,SubmitLine%400
```

The first two arguments passed to the original `packed.sbatch` are the experiment root and follow-up directory. The frozen base is at `<experiment-root>/model`. Relative to the follow-up directory, the six adapters are at `runs/<arm>-<seed>/trainer/checkpoint-<step>/`; the demo is at `ablations/runs/batch4-42/trainer/checkpoint-193/`. If accounting records have expired, inspect the course project storage area indicated by `base_model_name_or_path` in the pilot's archived adapter config and locate `runs/baseline-42/trainer/checkpoint-75`. The pilot config identifies the older experiment; the November 25 directory needs confirmation from disk.

To check a candidate tree, set `RUN_DIR` to that follow-up directory and `RECEIPTS` to the directory containing the archived `results/` and `ablations/` evidence. The command checks both required files and reports all missing or mismatched checkpoints in one pass. It uses Python 3.11 or newer.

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

Use a separate run directory for the reproduction. Rebuild the original two 770-row training exports and the 96 native development questions according to [data preparation](../data.md). On an allocated CUDA node follow the archived `train.sbatch` tasks 0–5 for `baseline` and `real`; they use seeds 42–44, run one 97-step epoch on the original 291-step schedule, and generate development answers at steps 25/50/75/97. Run `select.py --stage data --work "$RUN_DIR"` on those outputs. The resulting `data-dev-comparison.json` supplies the fresh checkpoint steps and adapter/config hashes. Evaluate all image conditions, including correct images, for the newly fitted models. Preserve these scores as a distinct reproduction alongside the historical comparison.

For the demonstration recipe, `ablations/lane.sh` task 0 trains and evaluates `batch4-42` in phase `dev`. Select its best of 50/100/150/193 by the same 96-question accuracy rule, with earlier checkpoints winning ties. Record the selected step, weight and config hashes with the new inference outputs.

## Recovery status, November 30

The project, its local consolidation copy and project-related temporary archives contained the early English pilot adapter with digest `f47f9eabe1c9c04a62e90c9f5de5a8b6fa8fd712251cbc10838a805b7c84e88d`. None supplied the seven selected adapter files above. The local Hugging Face cache had no copy of the pinned 4B base. This Mac had no mounted SuperPOD project filesystem or CUDA allocation. The read-only SSH probe for `superpod.ust.hk` stopped at DNS resolution, before authentication. Verification of the original cluster files and a live model run remain pending.
