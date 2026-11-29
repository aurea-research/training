"""Notebook orchestration helpers. ML work stays in the command-line scripts."""

import json
import os
import subprocess
import sys
from pathlib import Path


def dataset_path(root, version):
    if version:
        if len(version) != 64 or any(c not in "0123456789abcdef" for c in version):
            raise ValueError("Dataset version must be the SHA-256 of the published manifest")
        return root / version
    published = [p for p in root.iterdir() if p.is_dir() and (p / "manifest.json").is_file()]
    if not published:
        raise FileNotFoundError("No published dataset versions in the configured Drive folder")
    return max(published, key=lambda p: ((p / "manifest.json").stat().st_mtime_ns, p.name))


def validate(root):
    from data import open_manifest

    manifest, checksum = open_manifest(root)
    if root.name != checksum or manifest["format"] != "parquet" or manifest["compression"] != "zstd":
        raise ValueError("Drive dataset does not match its published ZSTD Parquet manifest")
    if not manifest["distribution"]["split"].get("validation"):
        raise ValueError("Publish a dataset containing a frozen validation split")
    return manifest, checksum


def check_mask(root, manifest, revision):
    from data import rows
    from tokenize_fim import MODEL, features, verify
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(MODEL, revision=revision)
    verify(tokenizer)
    row = next(rows(root, manifest, "train"))
    if row["tokenizer_revision"] != revision:
        raise ValueError("Dataset and training tokenizer revisions differ")
    example = features(tokenizer, row["prefix"], row["suffix"], row["completion"], row["valid_end"])
    labels = example["labels"]
    first = next(i for i, value in enumerate(labels) if value != -100)
    assert all(value == -100 for value in labels[:first])
    assert labels[first:] == example["input_ids"][first:]
    ids = labels[first:-1] if row["valid_end"] else labels[first:]
    assert tokenizer.decode(ids, skip_special_tokens=False, clean_up_tokenization_spaces=False) == row["completion"]
    if row["valid_end"]:
        assert labels[-1] == tokenizer.eos_token_id
    return {"context_labels_masked": first, "completion_labels": len(ids),
            "native_eos_supervised": row["valid_end"], "sequence_tokens": len(labels)}


def call(repo, script, args, capture=False, *, python=sys.executable):
    command = [python, str(repo / "training" / script), *map(str, args)]
    if not capture:
        subprocess.run(command, cwd=repo, check=True)
        return None
    result = subprocess.run(command, cwd=repo, text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    if result.returncode:
        if "out of memory" in result.stdout.lower():
            raise MemoryError("CUDA out of memory")
        raise RuntimeError(result.stdout[-4000:])
    lines = result.stdout.splitlines()
    for start in range(len(lines) - 1, -1, -1):
        if lines[start].startswith("{"):
            try:
                return json.loads("\n".join(lines[start:]))
            except ValueError:
                pass
    raise RuntimeError("Script did not produce metrics JSON")


def probe(repo, common, candidates, minimum_free=1024**3, *, python=sys.executable):
    outcomes = []
    for batch in candidates:
        try:
            metrics = call(repo, "train.py", [*common, "--batch-size", batch, "--probe"],
                           capture=True, python=python)
        except MemoryError:
            outcomes.append({"batch_size": batch, "status": "oom"})
            break
        metrics["status"] = "ok" if metrics["cuda_free_bytes"] >= minimum_free else "insufficient_headroom"
        outcomes.append(metrics)
        if metrics["status"] != "ok":
            break
    eligible = [result["batch_size"] for result in outcomes if result["status"] == "ok"]
    if not eligible:
        raise MemoryError("No batch size passed the VRAM probe with the configured headroom")
    return max(eligible), outcomes


def atomic_json(path, value):
    tmp = path.with_suffix(".tmp")
    with tmp.open("w", encoding="utf-8") as stream:
        json.dump(value, stream, indent=2)
        stream.write("\n")
        stream.flush()
        os.fsync(stream.fileno())
    tmp.replace(path)
