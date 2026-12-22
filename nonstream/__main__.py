"""Transcribe whole utterances with the independent local Metal model."""
import argparse
from contextlib import nullcontext
from dataclasses import asdict
import json
import os
from pathlib import Path
import sys

from .resources import WEIGHTS, TOKENIZER


def context_words(path: Path, root=None):
    """Use only the explicit context file. Never inspect the user's editor."""
    from tools.context_ner import EntityModel, Segmenter, default_root

    with path.open(encoding="utf-8") as stream:
        context = stream.read(4097)
    if len(context) > 4096:
        raise ValueError("The context file must contain at most 4096 characters")
    root = root or default_root()
    if not (root / "ner_model").is_dir():
        raise ValueError("Optional context model missing. Use --context-root")
    model = EntityModel(root, "general")
    words = Segmenter(root).words(context)
    return list(dict.fromkeys(e["text"] for e in model.entities(words)))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("pcm", nargs="+", help="16 kHz mono s16le file, or - for stdin")
    parser.add_argument("--weights", type=Path, default=os.environ.get("ASR_NONSTREAM_WEIGHTS", WEIGHTS))
    parser.add_argument("--tokenizer", type=Path, default=os.environ.get("ASR_NONSTREAM_TOKENIZER", TOKENIZER))
    parser.add_argument("--spoken", action="store_true", help="Keep spoken numbers and fillers")
    parser.add_argument("--hotword", action="append", default=[], help="Optional spelling hint, repeatable")
    parser.add_argument("--context-file", type=Path, help="Extract spelling hints from a UTF-8 text file")
    parser.add_argument("--context-root", type=Path, help="Folder with the optional local context package")
    output = parser.add_mutually_exclusive_group()
    output.add_argument("--json", action="store_true", help="Include sample ranges and raw model output")
    output.add_argument("--jsonl", action="store_true", help="Flush each completed segment immediately")
    args = parser.parse_args()
    if args.pcm.count("-") > 1:
        parser.error("Use stdin only once")
    if args.context_root and not args.context_file:
        parser.error("--context-root requires --context-file")
    try:
        from .recognizer import Recognizer, join
        if args.context_file:
            args.hotword.extend(context_words(args.context_file, args.context_root))
        recognizer = Recognizer(args.weights, args.tokenizer)
        for index, path in enumerate(args.pcm):
            with (nullcontext(sys.stdin.buffer) if path == "-" else open(path, "rb")) as stream:
                segments = recognizer.segments(stream, hotwords=args.hotword, spoken=args.spoken)
                if args.jsonl:
                    for segment in segments:
                        row = {"input_index": index, **asdict(segment)}
                        print(json.dumps(row, ensure_ascii=False), flush=True)
                    continue
                parts = list(segments)
            text = join(parts)
            if args.json:
                text = json.dumps({"text": text, "segments": [asdict(s) for s in parts]},
                                  ensure_ascii=False)
            print(text, flush=True)
    except (OSError, ValueError, RuntimeError, ImportError, OverflowError) as error:
        parser.exit(1, f"asr-nonstream: {error}\n")


if __name__ == "__main__":
    main()
