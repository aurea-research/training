"""Score base and adapter FIM completions without emitting source code."""

import argparse
import difflib
import hashlib
import itertools
import json
import time
import urllib.request
from collections import Counter
from pathlib import Path

from data import open_manifest, rows
from tokenize_fim import CONTROL, MIDDLE, PREFIX, SUFFIX, MODEL, REVISION, verify


def legacy_rows(path):
    with path.open(encoding="utf-8") as source:
        for line in source:
            row = json.loads(line)
            left, right = row["prompt"].removeprefix(PREFIX).removesuffix(MIDDLE).split(SUFFIX, 1)
            yield {**row, "prefix": left, "suffix": right, "ground_truth": row["completion"]}


def ollama_generate(model, row, args):
    payload = {
        "model": model, "raw": True, "stream": True, "truncate": False, "shift": False,
        "prompt": row["prompt"], "options": {
            "seed": 42, "temperature": 0, "num_ctx": 2048 + args.max_tokens,
            "num_predict": args.max_tokens, "stop": [*CONTROL, "<|endoftext|>"],
        },
    }
    request = urllib.request.Request(
        "http://127.0.0.1:11434/api/generate",
        json.dumps(payload).encode(), {"Content-Type": "application/json"},
    )
    start = time.perf_counter()
    first = None
    pieces = []
    with urllib.request.urlopen(request, timeout=120) as response:
        for raw in response:
            item = json.loads(raw)
            if "error" in item:
                raise RuntimeError("Ollama reported a generation error")
            if piece := item.get("response"):
                if first is None:
                    first = time.perf_counter() - start
                pieces.append(piece)
            if item.get("done"):
                break
        else:
            raise RuntimeError("Ollama response ended without a final event")
    tokens = item.get("eval_count", 0)
    elapsed = item.get("eval_duration", 0)
    return "".join(pieces), first, time.perf_counter() - start, item.get("done_reason"), tokens, elapsed / 1e9


def hf_generate(args, base_tokenizer):
    from unsloth import FastLanguageModel
    import torch

    model, tokenizer = FastLanguageModel.from_pretrained(
        model_name=MODEL, revision=args.revision, dtype=torch.float16,
        max_seq_length=2048 + args.max_tokens, load_in_4bit=True, use_exact_model_name=True,
        trust_remote_code=False,
    )
    if args.adapter:
        from peft import PeftModel

        model = PeftModel.from_pretrained(model, str(args.adapter))
    FastLanguageModel.for_inference(model)
    verify(tokenizer)
    if any(tokenizer.encode(c, add_special_tokens=False) != base_tokenizer.encode(c, add_special_tokens=False)
           for c in CONTROL):
        raise ValueError("Inference tokenizer disagrees with the reference tokenizer")
    eos = tokenizer.eos_token_id
    stops = [eos, *(tokenizer.get_added_vocab()[token] for token in CONTROL if token in tokenizer.get_added_vocab())]

    def generate(_model, row, _args):
        from transformers.generation.streamers import BaseStreamer

        class Timing(BaseStreamer):
            first = None
            count = 0

            def put(self, value):
                self.count += 1
                if self.count == 2:
                    self.first = time.perf_counter() - begin

            def end(self):
                pass

        features = tokenizer(row["prompt"], return_tensors="pt", add_special_tokens=False).to(model.device)
        if features.input_ids.shape[-1] > 2048:
            raise ValueError("Evaluation context exceeds the reference limit")
        timing = Timing()
        torch.cuda.synchronize()
        begin = time.perf_counter()
        with torch.inference_mode():
            output = model.generate(**features, max_new_tokens=args.max_tokens, do_sample=False,
                                    eos_token_id=stops, pad_token_id=eos, streamer=timing)
        torch.cuda.synchronize()
        elapsed = time.perf_counter() - begin
        generated = output[0, features.input_ids.shape[-1]:].tolist()
        terminated = bool(generated and generated[-1] in stops)
        text = tokenizer.decode(generated[:-1] if terminated else generated, clean_up_tokenization_spaces=False)
        return text, timing.first, elapsed, "stop" if terminated else "length", len(generated), elapsed

    return generate, torch.cuda.max_memory_allocated


def assess(row, output, tokenizer, finish):
    truth = row["ground_truth"]
    expected, observed = (tokenizer.encode(text, add_special_tokens=False) for text in (truth, output))
    prefix, suffix = row["prefix"], row["suffix"]
    duplicate = any(len(part) >= 32 and part in output for part in (prefix, suffix))
    explanation = output.strip().lower().startswith(("here is", "the missing code", "```", "<think>"))
    structural = bool(output.strip()) and not duplicate and not explanation and not any(c in output for c in CONTROL)
    return {
        "exact_match": output == truth,
        "edit_similarity": difflib.SequenceMatcher(None, output, truth, autojunk=False).ratio(),
        "token_accuracy": sum(a == b for a, b in zip(expected, observed)) / max(1, len(expected), len(observed)),
        "duplicates_context": duplicate, "explanation": explanation,
        "structural_compatible": structural, "natural_end": finish == "stop",
    }


def main():
    parser = argparse.ArgumentParser()
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--dataset", type=Path)
    source.add_argument("--legacy-holdout", type=Path)
    parser.add_argument("--verified-manifest", help="Reuse verification of an immutable manifest")
    parser.add_argument("--split", choices=("validation", "test"), default="validation")
    parser.add_argument("--engine", choices=("ollama", "transformers"), default="ollama")
    parser.add_argument("--model", default="qwen2.5-coder:1.5b-base")
    parser.add_argument("--adapter", type=Path)
    parser.add_argument("--revision", default=REVISION)
    parser.add_argument("--limit", type=int, default=50)
    parser.add_argument("--max-tokens", type=int, default=128)
    args = parser.parse_args()
    if not 1 <= args.max_tokens <= 1024 or args.limit < 1:
        parser.error("Invalid evaluation budget")
    if args.adapter and args.engine != "transformers":
        parser.error("Select the transformers engine for a PEFT adapter")
    if args.engine == "transformers":
        import unsloth  # Import before transformers to apply the runtime patches.
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(MODEL, revision=args.revision)
    verify(tokenizer)
    cuda_peak = lambda: None
    if args.engine == "ollama":
        generate = ollama_generate
    else:
        generate, cuda_peak = hf_generate(args, tokenizer)
    if args.dataset:
        manifest, checksum = open_manifest(args.dataset, args.verified_manifest)
        stream = rows(args.dataset, manifest, args.split)
    else:
        with args.legacy_holdout.open("rb") as source:
            checksum = hashlib.file_digest(source, "sha256").hexdigest()
        stream = legacy_rows(args.legacy_holdout)
    total = Counter()
    count = first_count = 0
    identity = hashlib.sha256()
    groups = {}
    for row in itertools.islice(stream, args.limit):
        if row.get("tokenizer_revision", args.revision) != args.revision:
            raise ValueError("Evaluation tokenizer revision does not match the dataset")
        if len(tokenizer.encode(row["prompt"], add_special_tokens=False)) > 2048:
            raise ValueError("Evaluation context exceeds 2048 tokens")
        text, first, elapsed, finish, tokens, engine_seconds = generate(args.model, row, args)
        metrics = assess(row, text, tokenizer, finish)
        total.update(metrics)
        group = groups.setdefault(row["lang"], Counter())
        group.update(metrics)
        group["count"] += 1
        count += 1
        identity.update(row["id"].encode() + b"\n")
        total.update({"latency_seconds": elapsed, "generated_tokens": tokens, "engine_seconds": engine_seconds})
        if first is not None:
            first_count += 1
            total["first_seconds"] += first
    if count == 0:
        raise RuntimeError("No evaluation examples in selected split")
    result = {
        "engine": args.engine, "model": args.model if args.engine == "ollama" else MODEL,
        "adapter": args.adapter is not None, "revision": args.revision,
        "count": count, "max_tokens": args.max_tokens, "evaluation_manifest_sha256": checksum,
        "sample_ids_sha256": identity.hexdigest(), "split": "legacy_holdout" if args.legacy_holdout else args.split,
        "means": {key: value / count for key, value in total.items()
                  if key not in ("first_seconds", "engine_seconds", "generated_tokens")},
        "first_observation": "text_chunk" if args.engine == "ollama" else "generated_token",
        "mean_first_seconds": total["first_seconds"] / first_count if first_count else None,
        "first_observations": first_count,
        "tokens_per_engine_second": total["generated_tokens"] / total["engine_seconds"] if total["engine_seconds"] else None,
        "cuda_peak_allocated_bytes": cuda_peak(),
        "syntax_validity": None, "functional_pass_rate": None,
        "by_language": {lang: {key: value if key == "count" else value / values["count"]
                               for key, value in values.items()} for lang, values in groups.items()},
    }
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
