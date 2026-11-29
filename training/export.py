"""Export an existing QLoRA adapter through Unsloth."""

import argparse
from pathlib import Path

from tokenize_fim import MODEL, REVISION, verify
from gguf_fim import verify_gguf


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--adapter", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--revision", default=REVISION)
    parser.add_argument("--merged", action="store_true")
    args = parser.parse_args()

    from unsloth import FastLanguageModel
    import torch
    from transformers import AutoTokenizer

    if not (args.adapter / "adapter_config.json").is_file():
        parser.error("The adapter directory must contain adapter_config.json")
    model, tokenizer = FastLanguageModel.from_pretrained(
        model_name=str(args.adapter), revision=args.revision, max_seq_length=2048,
        dtype=torch.float16, load_in_4bit=True, use_exact_model_name=True, trust_remote_code=False,
    )
    verify(tokenizer)
    args.output.mkdir(parents=False, exist_ok=False)
    model.save_pretrained(str(args.output / "adapter"))
    tokenizer.save_pretrained(str(args.output / "adapter"))
    verify(AutoTokenizer.from_pretrained(args.output / "adapter"))
    if args.merged:
        model.save_pretrained_merged(str(args.output / "merged"), tokenizer, save_method="merged_16bit")
        verify(AutoTokenizer.from_pretrained(args.output / "merged"))
    model.save_pretrained_gguf(str(args.output / "gguf"), tokenizer, quantization_method="q4_k_m")
    reference = AutoTokenizer.from_pretrained(MODEL, revision=args.revision)
    ggufs = list((args.output / "gguf").glob("*.gguf"))
    if len(ggufs) != 1:
        raise RuntimeError("Expected one complete GGUF artifact")
    verify_gguf(ggufs[0], reference)


if __name__ == "__main__":
    main()
