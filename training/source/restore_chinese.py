"""Recreate the 128 authored Chinese images and fetch the three pinned MemeXGen examples."""
import argparse
import hashlib
import json
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from urllib.request import urlopen

SOURCE = Path(__file__).resolve().parent
TRAINING = SOURCE.parent
FONT_URL = ("https://raw.githubusercontent.com/notofonts/noto-cjk/Sans2.004/"
            "Sans/OTF/SimplifiedChinese/NotoSansCJKsc-Bold.otf")
FONT_SHA256 = "b5f0d1a190a7f9b43c310a8850630af12553df32c4c050543f9059732d9b4c0a"


def check_file(path, expected):
    with path.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    if digest != expected:
        raise ValueError(f"{path.name}: expected {expected}, got {digest}")


def fetch(url, path):
    with urlopen(url, timeout=90) as response, path.open("wb") as out:
        shutil.copyfileobj(response, out)


def verify(images):
    expected = {}
    for split in ("train", "validation"):
        for line in (TRAINING / f"{split}.jsonl").read_text(encoding="utf-8").splitlines():
            row = json.loads(line)
            expected[Path(row["image"]).name] = row["image_sha256"]
    if len(expected) != 131 or {p.name for p in images.glob("*.png")} != expected.keys():
        raise ValueError("expected exactly 131 Chinese training and validation images")
    for name, digest in expected.items():
        check_file(images / name, digest)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--font", type=Path, help="Existing Noto Sans CJK SC Bold 2.004")
    parser.add_argument("--memexgen-images", type=Path, help="Local mirror of the three memexgen-us2ch-pair*.png files")
    args = parser.parse_args()
    images = TRAINING / "images"
    if not images.exists():
        with tempfile.TemporaryDirectory(dir=TRAINING) as tmp:
            scratch = Path(tmp)
            font = args.font
            if font is None:
                font = scratch / "NotoSansCJKsc-Bold.otf"
                fetch(FONT_URL, font)
            check_file(font, FONT_SHA256)
            pilot = scratch / "pilot"
            subprocess.run([sys.executable, SOURCE / "render_pilot.py", "--font", font,
                            "--output", pilot], check=True)
            rebuilt = pilot / "images"
            provenance = json.loads((SOURCE / "memexgen-provenance.json").read_text(encoding="utf-8"))
            for record in provenance["items"]:
                dest = rebuilt / Path(record["image"]).name
                if args.memexgen_images:
                    shutil.copyfile(args.memexgen_images / dest.name, dest)
                else:
                    url = record["source_url"].replace("github.com/", "raw.githubusercontent.com/").replace("/blob/", "/")
                    fetch(url, dest)
                check_file(dest, record["sha256"])
            verify(rebuilt)
            rebuilt.rename(images)
    verify(images)
    print("Verified 131 images (128 project originals and 3 MemeXGen examples).")


if __name__ == "__main__":
    main()
