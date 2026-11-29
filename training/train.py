"""Train Qwen Base with 4-bit QLoRA and completion-only supervision."""

import argparse
import json
import random
import time
import tempfile
from pathlib import Path

from colab_helpers import atomic_json
from data import open_manifest, rows
from tokenize_fim import MODEL, REVISION, features, verify


def collate(features_batch, pad_id, torch):
    width = max(len(row["input_ids"]) for row in features_batch)
    ids, labels, mask = [], [], []
    for row in features_batch:
        count = len(row["input_ids"])
        ids.append(row["input_ids"] + [pad_id] * (width - count))
        labels.append(row["labels"] + [-100] * (width - count))
        mask.append([1] * count + [0] * (width - count))
    return {key: torch.tensor(value) for key, value in
            (("input_ids", ids), ("labels", labels), ("attention_mask", mask))}


def shuffle(source, rng, size):
    buffer = []
    for item in source:
        if len(buffer) < size:
            buffer.append(item)
        else:
            index = rng.randrange(size)
            yield buffer[index]
            buffer[index] = item
    rng.shuffle(buffer)
    yield from buffer


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--revision", default=REVISION)
    parser.add_argument("--max-steps", type=int, required=True)
    parser.add_argument("--verified-manifest", help="Reuse verification of an immutable manifest")
    parser.add_argument("--batch-size", type=int, choices=(1, 2, 4), default=1)
    parser.add_argument("--save-steps", type=int, default=50)
    parser.add_argument("--shuffle-buffer", type=int, default=512)
    parser.add_argument("--resume", type=Path)
    parser.add_argument("--auto-resume", action="store_true")
    parser.add_argument("--probe", action="store_true")
    args = parser.parse_args()
    if min(args.max_steps, args.shuffle_buffer, args.save_steps) < 1:
        parser.error("Step counts and buffer must be positive")

    from unsloth import FastLanguageModel
    import torch
    from transformers import Trainer, TrainerCallback, TrainingArguments, set_seed

    manifest, checksum = open_manifest(args.dataset, args.verified_manifest)
    counts = manifest["distribution"]["split"]
    if not counts.get("train"):
        raise ValueError("Dataset has no training records")
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for this QLoRA configuration")
    set_seed(42)
    model, tokenizer = FastLanguageModel.from_pretrained(
        model_name=MODEL, revision=args.revision, max_seq_length=2048, dtype=torch.float16,
        load_in_4bit=True, use_exact_model_name=True, trust_remote_code=False,
    )
    verify(tokenizer)
    model = FastLanguageModel.get_peft_model(
        model, r=16, lora_alpha=16, lora_dropout=0, bias="none",
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
        use_gradient_checkpointing="unsloth", random_state=42,
    )

    if args.probe:
        from bitsandbytes.optim import AdamW8bit

        ids = tokenizer.encode("def sample(value):\n    return value + 1\n", add_special_tokens=False)
        sequence = (ids * (2048 // len(ids) + 1))[:2048]
        input_ids = torch.tensor([sequence] * args.batch_size, device=model.device)
        labels = input_ids.clone()
        labels[:, :-128] = -100
        optimizer = AdamW8bit((p for p in model.parameters() if p.requires_grad), lr=2e-4)
        for _ in range(4):
            with torch.autocast(device_type="cuda", dtype=torch.float16):
                loss = model(input_ids=input_ids, labels=labels).loss / 4
            loss.backward()
        optimizer.step()
        torch.cuda.synchronize()
        free, total = torch.cuda.mem_get_info()
        print(json.dumps({"batch_size": args.batch_size,
                          "cuda_peak_allocated_bytes": torch.cuda.max_memory_allocated(),
                          "cuda_peak_reserved_bytes": torch.cuda.max_memory_reserved(),
                          "cuda_free_bytes": free, "cuda_total_bytes": total}))
        return

    class Stream(torch.utils.data.IterableDataset):
        def __init__(self, split):
            self.split = split
            self.epoch = 0

        def set_epoch(self, epoch):
            self.epoch = epoch

        def __iter__(self):
            source = rows(args.dataset, manifest, self.split)
            if self.split == "train":
                source = shuffle(source, random.Random(42 + self.epoch), args.shuffle_buffer)
            for row in source:
                if row["tokenizer_revision"] != args.revision:
                    raise ValueError("Dataset tokenizer revision differs from training")
                yield features(tokenizer, row["prefix"], row["suffix"], row["completion"], row["valid_end"])

    args.output.mkdir(parents=True, exist_ok=True)
    metadata_path = args.output / "training-config.json"
    active = {
        "model": MODEL, "revision": args.revision, "dataset_manifest_sha256": checksum,
        "max_steps": args.max_steps, "batch_size": args.batch_size, "save_steps": args.save_steps,
        "shuffle_buffer": args.shuffle_buffer, "seed": 42, "precision": "fp16", "packing": False,
        "max_seq_length": 2048, "lora_rank": 16, "lora_alpha": 16, "lora_dropout": 0,
        "gradient_accumulation_steps": 4, "learning_rate": 2e-4, "optimizer": "adamw_8bit",
    }
    if args.auto_resume and not args.resume and metadata_path.exists():
        if json.loads(metadata_path.read_text()) != active:
            raise ValueError("The existing run uses different settings or a different dataset")
        finished = args.output / "completed.json"
        if finished.is_file() and (args.output / "adapter" / "adapter_model.safetensors").is_file():
            return
        complete = []
        for checkpoint in args.output.glob("checkpoint-*"):
            suffix = checkpoint.name.removeprefix("checkpoint-")
            if suffix.isdigit() and (checkpoint / "lacuna-checkpoint.json").is_file():
                marker = json.loads((checkpoint / "lacuna-checkpoint.json").read_text())
                if marker == {"manifest": checksum, "step": int(suffix)} and all(
                    (checkpoint / name).is_file()
                    for name in ("trainer_state.json", "optimizer.pt", "scheduler.pt", "rng_state.pth", "adapter_model.safetensors")
                ):
                    complete.append((int(suffix), checkpoint))
        if complete:
            args.resume = max(complete)[1]
    if args.resume:
        if args.resume.parent.resolve() != args.output.resolve() or not args.resume.is_dir():
            raise ValueError("Resume from a checkpoint inside the original output directory")
        if json.loads(metadata_path.read_text()) != active:
            raise ValueError("Resume requires the original manifest and training configuration")
    elif not metadata_path.exists() or not args.auto_resume:
        with metadata_path.open("x") as file:
            json.dump(active, file, indent=2)
        (args.output / "dataset-manifest.json").write_bytes((args.dataset / "manifest.json").read_bytes())

    train = Stream("train")
    example = next(iter(train))
    supervised = [value for value in example["labels"] if value != -100]
    assert supervised
    assert example["input_ids"][-len(supervised):] == supervised
    assert all(value == -100 for value in example["labels"][:-len(supervised)])
    # Decode without printing potentially private code.
    assert tokenizer.decode(supervised, skip_special_tokens=False, clean_up_tokenization_spaces=False)
    eval_present = bool(counts.get("validation"))
    settings = TrainingArguments(
        output_dir=str(args.output), max_steps=args.max_steps,
        per_device_train_batch_size=args.batch_size, per_device_eval_batch_size=1,
        gradient_accumulation_steps=4, learning_rate=2e-4, optim="adamw_8bit",
        gradient_checkpointing=True, fp16=True, bf16=False, seed=42, data_seed=42,
        save_steps=args.save_steps, logging_steps=10, report_to="none", dataloader_num_workers=0,
        eval_strategy="steps" if eval_present else "no", eval_steps=args.save_steps,
        prediction_loss_only=True, load_best_model_at_end=eval_present,
        metric_for_best_model="eval_loss" if eval_present else None,
    )
    class Telemetry(TrainerCallback):
        started = time.monotonic()

        def write(self, state, **values):
            with (args.output / "telemetry.jsonl").open("a") as stream:
                stream.write(json.dumps({"step": state.global_step, "utc_epoch": time.time(),
                                         "elapsed_seconds": time.monotonic() - self.started,
                                         "cuda_allocated_bytes": torch.cuda.memory_allocated(),
                                         "cuda_reserved_bytes": torch.cuda.memory_reserved(),
                                         "cuda_peak_bytes": torch.cuda.max_memory_allocated(), **values}) + "\n")

        def on_step_end(self, _args, state, control, **_):
            self.write(state, event="optimizer_step")

        def on_log(self, _args, state, control, logs=None, **_):
            self.write(state, event="trainer_log", metrics=logs or {})

        def on_save(self, _args, state, control, **_):
            path = args.output / f"checkpoint-{state.global_step}" / "lacuna-checkpoint.json"
            atomic_json(path, {"manifest": checksum, "step": state.global_step})
            self.write(state, event="checkpoint_saved")

    trainer = Trainer(
        model=model, args=settings, processing_class=tokenizer, train_dataset=train,
        eval_dataset=Stream("validation") if eval_present else None,
        callbacks=[Telemetry()],
        data_collator=lambda batch: collate(batch, tokenizer.pad_token_id or tokenizer.eos_token_id, torch),
    )
    trainer.train(resume_from_checkpoint=str(args.resume) if args.resume else None)
    trainer.save_state()
    target = args.output / "adapter"
    metrics = {"step": trainer.state.global_step, "manifest": checksum,
               "cuda_peak_allocated_bytes": torch.cuda.max_memory_allocated(),
               "cuda_peak_reserved_bytes": torch.cuda.max_memory_reserved()}
    if not target.exists():
        with tempfile.TemporaryDirectory(prefix=".adapter-", dir=args.output) as temporary:
            staging = Path(temporary) / "adapter"
            trainer.save_model(str(staging))
            staging.rename(target)
    if not (target / "adapter_model.safetensors").is_file():
        raise RuntimeError("Adapter directory lacks a complete set of weights")
    atomic_json(args.output / "completed.json", metrics)
    print(json.dumps(metrics))


if __name__ == "__main__":
    main()
