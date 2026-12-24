#!/usr/bin/env python3

import argparse
import hashlib
import sys
from pathlib import Path


CHECKPOINTS = {
    "baseline_official.ckpt": (
        "1afe72852fba0779989236c6c79c4b55b0e5a3aafdb2ef1bf26a0530d4d114f0",
        "baseline_official.ckpt",
    ),
    "dascoli_ce_ep12_best.ckpt": (
        "af33b762a11ce74ff9c0d79bf0e274bb6c02e19a2f5a26af4155f660fea0757b",
        "dascoli_ce_ep12_best.ckpt",
    ),
    "dascoli_ce_05_best.ckpt": (
        "ad2dfc2cac7511c5f9e07c04e309f1ed3207d990aebb642d0e586aa067fb7844",
        "dascoli_ce_05_best.ckpt",
    ),
    "mdsiglip_best.ckpt": (
        "8a72cb63975d96f85e439cbb37657ebcf3ac67bc66a9019ee1bfd25ad0fddde0",
        "mdsiglip_best.ckpt",
    ),
    "conformer_best.ckpt": (
        "2b2786f3e620ef92f3417382f0807f0d75bbe63438d0931c92cd97250e5230ea",
        "conformer_best.ckpt",
    ),
}


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024 * 64), b""):
            digest.update(block)
    return digest.hexdigest()


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("chunks_dir", type=Path)
    parser.add_argument("output_dir", type=Path)
    args = parser.parse_args()

    args.output_dir.mkdir(parents=True, exist_ok=True)
    for output_name, (expected_hash, prefix) in CHECKPOINTS.items():
        chunks = sorted(args.chunks_dir.glob(f"{prefix}.part-*"))
        if not chunks:
            print(f"Missing chunks for {prefix}", file=sys.stderr)
            continue

        output = args.output_dir / output_name
        with output.open("wb") as destination:
            for chunk in chunks:
                with chunk.open("rb") as source:
                    for block in iter(lambda: source.read(1024 * 1024 * 64), b""):
                        destination.write(block)

        actual_hash = sha256(output)
        if actual_hash != expected_hash:
            print(f"Checksum failed for {output}: {actual_hash}", file=sys.stderr)
            return 1
        print(f"{output}: verified")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
