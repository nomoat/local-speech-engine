"""Read only the checked files of the selected second-pass model."""
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import os
from pathlib import Path
import shutil

ROOT = Path(__file__).resolve().parents[1]
MODEL = Path(os.environ.get("ASR_MODEL", ROOT / "assets/model"))
WEIGHTS = MODEL / "metal"
TOKENIZER = WEIGHTS / "tokenizer.json"
FILES = {item["hub_path"]: item
         for item in json.loads((ROOT / "manifest.json").read_text(encoding="utf-8"))["files"]
         if "hub_path" in item}


def check_file(path, item):
    if not path.is_file():
        raise FileNotFoundError(f"Required local file is missing: {path}")
    if path.stat().st_size != item["size"]:
        raise ValueError(f"Unexpected size: {path}")
    with path.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != item["sha256"]:
            raise ValueError(f"Unsupported or damaged file: {path}")
    return path


def verify_weights(folder):
    def verify(i):
        name = f"1_0_0_0_{i}.metal.weight"
        return check_file(folder / name, FILES["metal/" + name])

    with ThreadPoolExecutor(max_workers=8) as pool:
        return list(pool.map(verify, range(16)))


def verify_tokenizer(path):
    return check_file(path, FILES["metal/tokenizer.json"])


def prompt_tokens(directory):
    file = check_file(directory / "prompt.json", FILES["metal/prompt.json"])
    return json.loads(file.read_text(encoding="utf-8"))


def calibration():
    return check_file(MODEL / "common/parameters.bin", FILES["common/parameters.bin"])


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights", type=Path, default=Path(os.environ.get("ASR_NONSTREAM_WEIGHTS", WEIGHTS)))
    parser.add_argument("--tokenizer", type=Path, default=Path(os.environ.get("ASR_NONSTREAM_TOKENIZER", TOKENIZER)))
    parser.add_argument("--install-tokenizer", type=Path, help="Copy a verified local tokenizer file")
    args = parser.parse_args()
    try:
        if args.install_tokenizer and not args.tokenizer.exists():
            source = verify_tokenizer(args.install_tokenizer)
            args.tokenizer.parent.mkdir(parents=True, exist_ok=True)
            with source.open("rb") as src, args.tokenizer.open("xb") as dst:
                shutil.copyfileobj(src, dst)
        verify_weights(args.weights)
        verify_tokenizer(args.tokenizer)
        prompt_tokens(args.weights)
        calibration()
    except (OSError, ValueError) as error:
        parser.error(str(error))
    print("Verified the Metal shards, tokenizer, prompt tokens and calibration.")
