"""Download the pinned HAI 21.03 recordings and verify the repository manifest."""

import argparse
import hashlib
from pathlib import Path
from shutil import copyfileobj
import sys
from tempfile import NamedTemporaryFile
from urllib.request import urlopen


ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = Path("data/source/hai_repo/hai-21.03")
MANIFEST = ROOT / "results/audit/hai_21_03_sha256.txt"
UPSTREAM_COMMIT = "2a814cebc9a66b06c9e5cd545e2d72e65d383737"
UPSTREAM = f"https://raw.githubusercontent.com/icsdataset/hai/{UPSTREAM_COMMIT}/hai-21.03"
RECORDINGS = {f"train{i}.csv.gz" for i in range(1, 4)} | {f"test{i}.csv.gz" for i in range(1, 6)}


def checksums():
    entries = {}
    for line in MANIFEST.read_text(encoding="utf-8").splitlines():
        digest, relative_path = line.split()
        path = Path(relative_path)
        if (path.parent != DATA_DIR or path.name not in RECORDINGS or path.name in entries
                or len(digest) != 64 or any(char not in "0123456789abcdef" for char in digest)):
            raise ValueError(f"Invalid HAI manifest entry: {line}")
        entries[path.name] = digest
    if entries.keys() != RECORDINGS:
        raise ValueError("The manifest must list all eight HAI 21.03 recordings.")
    return entries


def sha256(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def download(target, expected):
    with NamedTemporaryFile(dir=target.parent, prefix=f".{target.name}.", suffix=".part",
                            delete=False) as stream:
        temporary = Path(stream.name)
    try:
        with urlopen(f"{UPSTREAM}/{target.name}", timeout=45) as response, temporary.open("wb") as stream:
            copyfileobj(response, stream, length=1024 * 1024)
        if sha256(temporary) != expected:
            raise ValueError(f"SHA-256 mismatch for downloaded {target.name}.")
        temporary.replace(target)
    finally:
        temporary.unlink(missing_ok=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify-only", action="store_true", help="Check local files without downloading.")
    args = parser.parse_args()
    destination = ROOT / DATA_DIR
    try:
        entries = checksums()
        if not args.verify_only:
            destination.mkdir(parents=True, exist_ok=True)
        for name, expected in entries.items():
            target = destination / name
            if not target.is_file() or sha256(target) != expected:
                if args.verify_only:
                    raise ValueError(f"Missing file or SHA-256 mismatch: {target}")
                print(f"Downloading {name} from {UPSTREAM_COMMIT[:12]}...", flush=True)
                download(target, expected)
            print(f"OK {name} (SHA-256)", flush=True)
    except (OSError, ValueError) as error:
        print(f"HAI download/check failed: {error}", file=sys.stderr)
        return 1
    print(f"Verified {len(entries)} HAI 21.03 recordings in {destination}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
