"""Restore the 60 selected MemeBench originals and 45 project edit files."""

import argparse
import hashlib
import io
import json
import os
import tempfile
from pathlib import Path
from urllib.request import urlopen
from zipfile import ZipFile

from PIL import Image, ImageChops


DATA = Path(__file__).resolve().parent
STUDY = DATA / "study"
UPSTREAM = "https://huggingface.co/datasets/anonymous-neurips-2026/memebench/resolve"


def check(raw, digest, path):
    if hashlib.sha256(raw).hexdigest() != digest:
        raise ValueError(f"SHA-256 mismatch for {path}")


def install(path, digest, make_bytes):
    if path.exists():
        check(path.read_bytes(), digest, path)
        return
    raw = make_bytes()
    check(raw, digest, path)
    path.parent.mkdir(parents=True, exist_ok=True)
    stream = tempfile.NamedTemporaryFile(dir=path.parent, delete=False)
    temp = Path(stream.name)
    try:
        with stream:
            stream.write(raw)
        os.replace(temp, path)
    finally:
        temp.unlink(missing_ok=True)


def restore_source(root, mirror, relative, digest, url):
    def read():
        if mirror is not None:
            return (mirror / relative).read_bytes()
        with urlopen(url, timeout=60) as response:
            return response.read()

    install(root / relative, digest, read)


def apply_edit(base, recipe, archive):
    image = base.crop(recipe["crop"])
    box = recipe["bbox"]
    if box:
        area = image.crop(box)
        residual = Image.frombytes("RGB", area.size, archive.read(recipe["residual"]))
        image.paste(ImageChops.add_modulo(area, residual), box)
    encoded = io.BytesIO()
    image.save(encoded, format="PNG")
    return encoded.getvalue()


def restore(assets, mirror):
    selection = json.loads((STUDY / "selection.json").read_bytes())
    families = json.loads((STUDY / "pairs.json").read_bytes())
    metadata = json.loads((STUDY / "config.json").read_bytes())["metadata"]
    original_paths = {}
    for row in selection:
        restore_source(assets, mirror, row["image_path"], row["image_sha256"],
                       row["source_image_url"])
        original_paths[row["source_id"]] = assets / row["image_path"]
    restore_source(assets, mirror, "candidates/raw/memebench-metadata.jsonl",
                   metadata["sha256"], f"{UPSTREAM}/{metadata['revision']}/metadata.jsonl")

    with ZipFile(DATA / "memebench-edit-deltas.zip") as archive:
        recipes = json.loads(archive.read("index.json"))
        for family in families:
            original = family["variants"]["original"]
            for kind in ("original", "edited", "sham"):
                variant = family["variants"][kind]
                base_path = original_paths[family["source_id"]] if kind == "original" else assets / original["image_path"]
                digest = variant["image_sha256"]
                with Image.open(base_path) as source:
                    rgb = source.convert("RGB")
                    install(assets / variant["image_path"], digest,
                            lambda: apply_edit(rgb, recipes[digest], archive))
    count = sum(len(family["variants"]) for family in families)
    print(f"Verified {len(selection)} original sources, {count} edit-study files and the pinned metadata.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--assets", type=Path, default=DATA / "assets",
                        help="destination for restored assets (default: data/assets)")
    parser.add_argument("--mirror", type=Path, help="read original sources from a local data/assets directory")
    args = parser.parse_args()
    restore(args.assets, args.mirror)
