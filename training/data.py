"""Stream verified dataset shards without loading all examples."""

import hashlib
import json
import re
from pathlib import Path


def shard_path(root, shard):
    name = shard["name"]
    if Path(name).name != name or not re.fullmatch(r"(train|validation|test)-[0-9]+\.(parquet|jsonl)", name):
        raise ValueError("Invalid shard name")
    checksum = shard["sha256"]
    if not re.fullmatch(r"[0-9a-f]{64}", checksum):
        raise ValueError("Invalid shard checksum")
    path = root / name
    if not path.is_file() and name.endswith(".parquet"):
        return root.parent / "objects" / (checksum + ".parquet")
    return path


def open_manifest(root, verified_sha=None):
    raw = (root / "manifest.json").read_bytes()
    manifest = json.loads(raw)
    if manifest["schema"] != 1 or manifest["format"] not in ("jsonl", "parquet"):
        raise ValueError("Unsupported dataset manifest")
    checksum = hashlib.sha256(raw).hexdigest()
    if verified_sha is not None and verified_sha != checksum:
        raise ValueError("Manifest changed since shard verification")
    if verified_sha is None:
        for shard in manifest["shards"]:
            with shard_path(root, shard).open("rb") as source:
                if hashlib.file_digest(source, "sha256").hexdigest() != shard["sha256"]:
                    raise ValueError("Shard checksum mismatch")
    return manifest, checksum


def rows(root, manifest, split):
    for shard in manifest["shards"]:
        name = shard["name"]
        if not name.startswith(split + "-"):
            continue
        path = shard_path(root, shard)
        if manifest["format"] == "jsonl":
            with path.open(encoding="utf-8") as source:
                for line in source:
                    yield json.loads(line)
        else:
            from pyarrow.parquet import ParquetFile

            with ParquetFile(path) as source:
                for batch in source.iter_batches(batch_size=128):
                    yield from batch.to_pylist()
