#!/usr/bin/env python3
"""Build a separate pack for the affected 1214 FITQ 3.0 bpw TP4 revision.

Usage: python tools/ds4/repair_fitq_1214.py PACK NEW_PACK

Revision ab1dc6d72510440c5a2df2ff29d4b3fe9e11b91e has one rot_out
for each fused gate_up record. The routed up half needs a 128-point
inverse transform, while gate and shared up keep their 64-point blocks.
This reads the entire model to verify its identity. Keep the pack and
weights stable during the run. External tables must already be configured.

Use NEW_PACK only with an engine that honors separate gate and up widths.
Select the original pack again to roll back.
"""

import argparse
import hashlib
from pathlib import Path
import re
import shutil


MODEL_SHA256 = "e316d267a09c07c62fdeba34e050db51d2af135bdfcefeb7b6f710ed20149829"
INDEX_SHA256 = "676c12ac4350c289b01eceff55b8ffd6892563a569d7d9d178831c8b7889b42e"
FIXED_SHA256 = "6b5420d3fcbd7caacc5b0e78fd19dc0e486600049b7c2f621143543965def0b5"


def corrected_index(data: bytes) -> bytes:
    if hashlib.sha256(data).hexdigest() != INDEX_SHA256:
        raise ValueError("unsupported fitq.txt SHA-256 (expected the original LF index)")
    # Match only the eighth field of routed W3 entries. Leave offsets and signs intact.
    fixed, count = re.subn(
        rb"^(f layers\.\d+\.ffn\.experts\.\d+\.w3 -?\d+ 0 2304 5120 1024 )64 ",
        rb"\g<1>128 ", data, flags=re.MULTILINE,
    )
    if count != 40 * 384 or hashlib.sha256(fixed).hexdigest() != FIXED_SHA256:
        raise ValueError("unexpected routed W3 count or corrected index SHA-256")
    return fixed


def repair(pack: Path, out: Path) -> None:
    if out.exists() or out.is_symlink():
        raise FileExistsError("choose a new output directory")
    if pack.resolve() in out.resolve().parents:
        raise ValueError("choose an output directory outside the source pack")
    fixed = corrected_index((pack / "fitq.txt").read_bytes())
    config = (pack / "ds4.txt").read_bytes()
    tensors = (pack / "tensors.txt").read_bytes()

    # Verify the file the loader will actually open, including when it is a symlink.
    dirs = [line[10:] for line in config.decode().splitlines() if line.startswith("model_dir ")]
    files = [line.split() for line in tensors.splitlines() if line.startswith(b"f")]
    if (len(dirs) != 1 or not Path(dirs[0]).is_absolute() or b"format fitq" not in config.splitlines()
            or not files or files[0] != [b"file", b"0", b"model.fitq"]
            or any(len(row) != 3 or row[:2] != [b"file", str(i).encode()] for i, row in enumerate(files))):
        raise ValueError("expected a FITQ pack with model.fitq at file 0")
    digest = hashlib.sha256()
    with (Path(dirs[0]) / "model.fitq").open("rb") as weights:
        for block in iter(lambda: weights.read(8 << 20), b""):
            digest.update(block)
    if digest.hexdigest() != MODEL_SHA256:
        raise ValueError("unsupported model.fitq SHA-256")

    out.mkdir()
    (out / "ds4.txt").write_bytes(config)
    (out / "tensors.txt").write_bytes(tensors)
    shutil.copyfile(pack / "engram.bin", out / "engram.bin")
    (out / "tokenizer").mkdir()
    for name in ("vocab.json", "merges.txt", "token_type.json", "tokenizer.json", "chat_template.jinja"):
        shutil.copyfile(pack / "tokenizer" / name, out / "tokenizer" / name)
    (out / "fitq.txt").write_bytes(fixed)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("pack", type=Path)
    parser.add_argument("new_pack", type=Path)
    args = parser.parse_args()
    try:
        repair(args.pack, args.new_pack)
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
