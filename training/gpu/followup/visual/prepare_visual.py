"""Freeze question-matched correct-image, different-image and text-only inputs."""
import argparse
from collections import defaultdict
from hashlib import file_digest, sha256
import json
from pathlib import Path
import random
import sys
from zipfile import ZipFile


LABELS = "ABCD"
SEED = 6000
EXPECTED = {"dev": (96, 96), "test": (816, 134)}


def digest(path):
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def dump(path, value):
    data = (json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True) + "\n").encode()
    if path.exists():
        if path.read_bytes() != data:
            raise ValueError(f"Choose a new output directory for changed settings: {path}")
        return
    path.write_bytes(data)


def stable_random(*key):
    return random.Random("|".join(map(str, (SEED, *key))))


def pair_images(groups, blocked, question_type):
    """A deterministic one-to-one mapping within type, shared across model arms."""
    groups = sorted(groups)
    stable_random("donors", question_type).shuffle(groups)
    for offset in range(1, len(groups)):
        donors = groups[offset:] + groups[:offset]
        if all(frozenset((a, b)) not in blocked for a, b in zip(groups, donors)):
            return dict(zip(groups, donors))
    raise ValueError(f"No valid circular image assignment for {question_type}")


def prepare(native, split, output, archives=None, exclusions=None):
    # Use the original study's exact RGB and grayscale perceptual screening.
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from prepare_data import describe, similarity

    source_manifest = json.loads((native / "manifest.json").read_bytes())
    inputs = native / "inputs.jsonl"
    if digest(inputs) != source_manifest["inputs_sha256"]:
        raise ValueError("The input ledger does not match its native manifest")
    rows = [json.loads(line) for line in inputs.read_text().splitlines()]
    if split == "test":
        pilot_ids = set(source_manifest["pilot_group_ids"])
        rows = [r for r in rows if r["group_id"] not in pilot_ids]
    by_group = {r["group_id"]: r for r in rows}
    if (len(rows), len(by_group)) != EXPECTED[split] or len({r["id"] for r in rows}) != len(rows):
        raise ValueError("Unexpected frozen cohort")
    output.mkdir(parents=True, exist_ok=True)
    (output / "images").mkdir(exist_ok=True)
    visuals = {}
    # Native-dev rows have source filenames but no ZIP member metadata.
    dev_members = {}
    if archives and split == "dev":
        required_names = {r["source_image"] for r in by_group.values()}
        for path in sorted(archives.glob("semeval-*.zip")):
            with ZipFile(path) as archive:
                for member in archive.namelist():
                    name = Path(member).name
                    if name in required_names:
                        if name in dev_members:
                            raise ValueError(f"Duplicate source image name across official archives: {name}")
                        dev_members[name] = (path, member)
    # Test inputs in the local handoff omit image bytes. Their exact ZIP member
    # and encoded-byte digest are in the original manifest.
    for group, row in by_group.items():
        name = Path(row["image"])
        if name.parts != ("images", name.name):
            raise ValueError(f"Invalid relative image path: {name}")
        existing = native / name
        target = output / name
        if target.is_file():
            data = target.read_bytes()
        elif existing.is_file():
            data = existing.read_bytes()
        elif archives and split == "test":
            entry = source_manifest["image_groups"][group]
            with ZipFile(archives / f"semeval-{entry['archive_split']}.zip") as archive:
                data = archive.read(entry["source_member"])
        elif row["source_image"] in dev_members:
            path, member = dev_members[row["source_image"]]
            with ZipFile(path) as archive:
                data = archive.read(member)
        else:
            raise FileNotFoundError(f"{existing} is missing; supply the official image archives via --archives")
        if sha256(data).hexdigest() != row["image_sha256"]:
            raise ValueError(f"Image bytes changed: {name}")
        if not target.exists():
            target.write_bytes(data)
        _, visuals[group] = describe(data)

    groups = sorted(by_group)
    blocked = {frozenset((a, b)) for i, a in enumerate(groups) for b in groups[:i]
               if similarity(visuals[a], visuals[b]) or similarity(visuals[b], visuals[a])}
    exclusion_files = [Path(__file__).with_name("test-template-exclusions.json")] if split == "test" else []
    if exclusions is not None:
        exclusion_files.append(exclusions)
    for path in exclusion_files:
        for pair in json.loads(path.read_bytes()):
            if (not isinstance(pair, list) or len(pair) != 2 or not all(isinstance(item, str) for item in pair)
                    or len(set(pair)) != 2 or not set(pair) <= by_group.keys()):
                raise ValueError("Each exclusion must be a pair of distinct cohort group IDs")
            blocked.add(frozenset(pair))
    groups_by_type = defaultdict(set)
    for row in rows:
        groups_by_type[row["question_type"]].add(row["group_id"])
    mapping = {kind: pair_images(ids, blocked, kind) for kind, ids in groups_by_type.items()}
    cases = []
    for row in rows:
        donor = by_group[mapping[row["question_type"]][row["group_id"]]]
        permutation = list(range(4))
        rng = stable_random("order", row["id"])
        while any(i == j for i, j in enumerate(permutation)):
            rng.shuffle(permutation)
        cases.append({k: row[k] for k in ("id", "group_id", "question_type", "image", "image_sha256",
                                         "source_image", "question", "options")} |
                     {"wrong_group_id": donor["group_id"], "wrong_image": donor["image"],
                      "wrong_image_sha256": donor["image_sha256"], "permutation": permutation})
    manifest = {"version": 1, "seed": SEED, "split": split, "source_inputs_sha256": digest(inputs),
                "source_manifest_sha256": digest(native / "manifest.json"),
                "blocked_group_pairs": sorted(sorted(pair) for pair in blocked), "cases": cases}
    dump(output / "manifest.json", manifest)
    return manifest


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--native", required=True, type=Path, help="Frozen native directory with inputs.jsonl")
    parser.add_argument("--split", required=True, choices=EXPECTED)
    parser.add_argument("--out", required=True, type=Path, help="New prepared view directory")
    parser.add_argument("--archives", type=Path, help="Directory containing semeval-{training,dev,test}.zip")
    parser.add_argument("--exclude-pairs", type=Path, help="JSON list of additional original/donor group ID pairs to exclude")
    args = parser.parse_args()
    result = prepare(args.native, args.split, args.out, args.archives, args.exclude_pairs)
    print(f"{args.split}: {len(result['cases'])} cases; manifest {digest(args.out / 'manifest.json')}")
