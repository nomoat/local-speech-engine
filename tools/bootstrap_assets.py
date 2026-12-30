"""Install verified model data from Hugging Face or an existing local copy."""

import argparse
import gzip
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import struct
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def verify(path, entry):
    if (not path.is_file() or path.stat().st_size != entry["size"]
            or sha256(path) != entry["sha256"]):
        raise ValueError(f"Size or SHA-256 mismatch: {path}. Move the invalid file aside and retry.")


def unpack(staged, entry):
    """Replace a verified gzip file from the Hub with its contents."""
    if sha256(staged) != entry["gzip_sha256"]:
        raise ValueError(f"SHA-256 mismatch: {entry['hub_path']}. Retry the download.")
    plain = staged.with_name(staged.name + ".plain")
    with gzip.open(staged, "rb") as packed, plain.open("wb") as out:
        shutil.copyfileobj(packed, out)
    plain.replace(staged)


def fetch(hub, names, folder):
    """Download public files with the Hugging Face CLI, or with curl on a Mac without it."""
    if shutil.which("hf"):
        subprocess.run(["hf", "download", hub["repo_id"], *names, "--revision",
                        hub["revision"], "--local-dir", str(folder)], check=True)
        return
    for number, name in enumerate(names, 1):
        print(f"Downloading {number} of {len(names)}: {name}", flush=True)
        subprocess.run(["curl", "--fail", "--location", "--retry", "3", "--progress-bar", "--create-dirs",
                        "--output", str(folder / name),
                        f"https://huggingface.co/{hub['repo_id']}/resolve/{hub['revision']}/{name}"], check=True)


def install(hub, entries, offline, *, destination=None, source=None, checkout=None):
    if not entries:
        raise ValueError("No matching model files in manifest.json.")
    root = destination or ROOT
    root.mkdir(parents=True, exist_ok=True)
    missing = []
    for entry in entries:
        target = root / (entry.get("app_path", entry["hub_path"]) if destination else entry["path"])
        if target.exists() or target.is_symlink():
            verify(target, entry)
        else:
            missing.append((target, entry))
    if not missing:
        return
    if offline and not (source or checkout):
        raise ValueError("Missing model files in offline mode: " +
                         ", ".join(e["path"] for _, e in missing))
    if not re.fullmatch(r"[a-f0-9]{40}", hub["revision"]):
        raise ValueError("manifest.json must pin a full Hub commit ID.")

    # Stage every file on the destination volume before publishing any of them.
    with tempfile.TemporaryDirectory(dir=root, prefix="build.hf-") as scratch:
        scratch = Path(scratch)
        download = []
        for _, entry in missing:
            name = entry["hub_path"]
            local = None
            if source:
                local = source / name
            elif checkout:
                local = checkout / entry["path"]
            elif destination and name.endswith(".metal.weight"):
                # Reuse the previous app's verified files when upgrading.
                prior = root.parent / "SecondPass" / Path(name).name
                if prior.is_file() and not prior.is_symlink() and sha256(prior) == entry["sha256"]:
                    local = prior
            if local is None:
                download.append(name)
                continue
            staged = scratch / name
            staged.parent.mkdir(parents=True, exist_ok=True)
            if sys.platform != "darwin" or subprocess.call(
                    ["/bin/cp", "-c", local, staged], stderr=subprocess.DEVNULL):
                shutil.copyfile(local, staged)
        if download:
            fetch(hub, download, scratch)
        for _, entry in missing:
            if "gzip_sha256" in entry and not checkout:
                unpack(scratch / entry["hub_path"], entry)
            verify(scratch / entry["hub_path"], entry)
        for target, entry in missing:
            target.parent.mkdir(parents=True, exist_ok=True)
            try:
                os.link(scratch / entry["hub_path"], target)
            except FileExistsError:
                verify(target, entry)


def developer_files():
    """Generate headers for the static iOS SDK and the portable exporter."""
    common = ROOT / "assets/model/common"
    values = struct.unpack("<402f", (common / "parameters.bin").read_bytes())

    def numbers(items):
        return ", ".join(f"{v:.9e}f" for v in items)

    def rows(begin, end, width):
        return ",\n".join("    {" + numbers(values[i:i + width]) + "}"
                          for i in range(begin, end, width))

    feature = (
        "#pragma once\nnamespace asr::cmvn {\n"
        f"inline constexpr float mean[] = {{{numbers(values[:80])}}};\n"
        f"inline constexpr float invstd[] = {{{numbers(values[80:160])}}};\n"
        "}\n"
    )
    scales = (
        "#pragma once\nnamespace asr {\n"
        f"inline constexpr float kDecoderScale[12][4] = {{\n{rows(160, 208, 4)}\n}};\n"
        f"inline constexpr float kFrontScale = {numbers(values[208:209])};\n"
        f"inline constexpr float kAudioScale = {numbers(values[209:210])};\n"
        f"inline constexpr float kAcousticScale[24][8] = {{\n{rows(210, 402, 8)}\n}};\n"
        "}\n"
    )
    for path, data in [("src/cmvn.h", feature.encode()), ("src/scales.h", scales.encode()),
                       ("vocab.bin", (common / "vocab.bin").read_bytes())]:
        target = ROOT / "solution" / path
        if target.exists() or target.is_symlink():
            if not target.is_file() or target.read_bytes() != data:
                raise ValueError(f"Move the previous generated file aside and retry: {target}")
            continue
        target.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=target.parent) as scratch:
            staged = Path(scratch) / target.name
            staged.write_bytes(data)
            os.link(staged, target)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    selection = parser.add_mutually_exclusive_group()
    selection.add_argument("--portable", action="store_true", help="MLX and ONNX Runtime on CPU")
    selection.add_argument("--second-pass", action="store_true", help="Metal model, tokenizer and calibration")
    selection.add_argument("--context", action="store_true", help="Entity models and lexicon")
    selection.add_argument("--tinyasr", action="store_true", help="TinyASR models for Chinese and English")
    selection.add_argument("--all", action="store_true", help="Install every format of the main model")
    local = parser.add_mutually_exclusive_group()
    local.add_argument("--from-dir", type=Path, help="Read an existing Hugging Face directory without networking")
    local.add_argument("--from-checkout", type=Path, help=argparse.SUPPRESS)
    parser.add_argument("--app-support", type=Path, help=argparse.SUPPRESS)
    parser.add_argument("--offline", action="store_true", help="Never download missing files")
    args = parser.parse_args()
    manifest = json.loads((ROOT / "manifest.json").read_text(encoding="utf-8"))
    model = manifest["tinyasr" if args.tinyasr else "model"]
    if args.tinyasr:
        install(model["huggingface"], model["files"], args.offline, destination=args.app_support,
                source=args.from_dir, checkout=args.from_checkout)
        print(f"Verified {len(model['files'])} TinyASR files.")
        return
    files = [entry for entry in manifest["files"] if "hub_path" in entry]
    if args.portable:
        groups = ("weights/", "network.onnx")
    elif args.context:
        groups = ("context/",)
    elif args.second_pass:
        groups = ("metal/", "common/parameters.bin")
    elif args.all:
        groups = ("",)
    else:
        groups = ("common/", "cpu/", "vad/")
    selected = [f for f in files if f["hub_path"].startswith(groups)]
    install(model["huggingface"], selected, args.offline, destination=args.app_support,
            source=args.from_dir, checkout=args.from_checkout)
    if not args.app_support and any(f["hub_path"] == "common/vocab.bin" for f in selected):
        developer_files()
    print(f"Verified {len(selected)} model files for {model['model_version']}.")


if __name__ == "__main__":
    try:
        main()
    except subprocess.CalledProcessError:
        sys.exit("Download failed. Check your connection and retry the setup command.")
    except (OSError, ValueError) as error:
        sys.exit(str(error))
