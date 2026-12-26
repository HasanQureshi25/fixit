"""Fine-tune Qwen3.5-2B with bf16 LoRA using Unsloth and export to Q8 GGUF.

Defaults match DESIGN.md:
- batch_size=1, grad_accum=8, max_seq_length=1024, lora_rank=16, lr=2e-4, epochs=2, bf16
- Vision layers off (text-only Python error explanation)
- Saves LoRA adapter + optional Q8_0 GGUF + Ollama Modelfile + real metrics JSON.
"""

import argparse
import json
import time
from pathlib import Path

from unsloth import FastLanguageModel  # must be imported before trl/transformers
import torch
from datasets import Dataset
from trl import SFTConfig, SFTTrainer

ROOT = Path(__file__).resolve().parent.parent
MODELS_DIR = ROOT / "models"


def load_chat_dataset(jsonl_path: Path, tokenizer) -> Dataset:
    texts = []
    with jsonl_path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            msgs = row["messages"]
            # Render using the exact model chat template so training matches inference.
            try:
                text = tokenizer.apply_chat_template(
                    msgs,
                    tokenize=False,
                    add_generation_prompt=False,
                    enable_thinking=False,
                )
            except TypeError:
                text = tokenizer.apply_chat_template(
                    msgs,
                    tokenize=False,
                    add_generation_prompt=False,
                )
            if not text.strip():
                continue
            texts.append(text)
    if not texts:
        raise ValueError(f"No valid training examples found in {jsonl_path}")
    return Dataset.from_dict({"text": texts})


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=str, required=True)
    parser.add_argument("--name", type=str, default="fixit_500")
    parser.add_argument("--model", type=str, default="unsloth/Qwen3.5-2B")
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--max-seq-length", type=int, default=1024)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--grad-accum", type=int, default=8)
    parser.add_argument("--lora-rank", type=int, default=16)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--load-in-4bit", action="store_true", help="Fallback if bf16 OOMs")
    parser.add_argument("--export-gguf", action="store_true")
    parser.add_argument("--max-steps", type=int, default=-1)
    args = parser.parse_args()

    data_path = Path(args.data)
    if not data_path.exists():
        raise FileNotFoundError(f"Training data not found: {data_path}")

    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    out_lora = MODELS_DIR / f"{args.name}_lora"
    out_gguf = MODELS_DIR / f"{args.name}_gguf"

    print(f"Loading model: {args.model}")
    print(f"Precision: {'4-bit QLoRA' if args.load_in_4bit else 'bf16 LoRA'} | max_seq_length={args.max_seq_length}")
    print(f"Settings: batch={args.batch_size}, grad_accum={args.grad_accum}, rank={args.lora_rank}, lr={args.lr}, epochs={args.epochs}")

    torch.cuda.reset_peak_memory_stats()
    model, tokenizer = FastLanguageModel.from_pretrained(
        model_name=args.model,
        max_seq_length=args.max_seq_length,
        dtype=torch.bfloat16,
        load_in_4bit=args.load_in_4bit,
    )

    # Keep vision layers off for text-only fine-tuning (saves VRAM on 6 GB GPU).
    model = FastLanguageModel.get_peft_model(
        model,
        r=args.lora_rank,
        lora_alpha=args.lora_rank,
        lora_dropout=0,
        bias="none",
        target_modules=[
            "q_proj", "k_proj", "v_proj", "o_proj",
            "gate_proj", "up_proj", "down_proj",
        ],
        use_gradient_checkpointing="unsloth",
        random_state=42,
    )

    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    dataset = load_chat_dataset(data_path, tokenizer)
    print(f"Loaded {len(dataset)} formatted chat examples from {data_path}")
    print("Sample rendered tail:", repr(dataset[0]["text"][-120:]))

    sft_args = SFTConfig(
        output_dir=str(MODELS_DIR / f"{args.name}_ckpts"),
        dataset_text_field="text",
        max_length=args.max_seq_length,
        packing=False,
        per_device_train_batch_size=args.batch_size,
        gradient_accumulation_steps=args.grad_accum,
        warmup_ratio=0.05,
        num_train_epochs=args.epochs,
        max_steps=args.max_steps,
        learning_rate=args.lr,
        bf16=True,
        fp16=False,
        logging_steps=5,
        save_strategy="no",
        optim="adamw_8bit",
        weight_decay=0.01,
        lr_scheduler_type="linear",
        seed=42,
        report_to="none",
    )

    trainer = SFTTrainer(
        model=model,
        processing_class=tokenizer,
        train_dataset=dataset,
        args=sft_args,
    )

    t0 = time.time()
    train_result = trainer.train()
    elapsed = time.time() - t0
    peak_gb = torch.cuda.max_memory_allocated() / (1024 ** 3)

    losses = [
        log["loss"] for log in trainer.state.log_history if "loss" in log
    ]
    print("\n=== TRAINING SUMMARY ===")
    print(f"Examples:        {len(dataset)}")
    print(f"Epochs:          {args.epochs}")
    print(f"Time:            {elapsed:.1f}s ({elapsed / 60:.2f} min)")
    print(f"Peak GPU memory: {peak_gb:.2f} GB")
    if losses:
        print(f"First loss:      {losses[0]:.4f}")
        print(f"Final loss:      {losses[-1]:.4f}")
    print(f"Train loss avg:  {train_result.training_loss:.4f}")

    model.save_pretrained(str(out_lora))
    tokenizer.save_pretrained(str(out_lora))
    print(f"Saved LoRA adapter to {out_lora}")

    metrics = {
        "name": args.name,
        "model": args.model,
        "examples": len(dataset),
        "epochs": args.epochs,
        "precision": "4bit" if args.load_in_4bit else "bf16",
        "max_seq_length": args.max_seq_length,
        "batch_size": args.batch_size,
        "grad_accum": args.grad_accum,
        "lora_rank": args.lora_rank,
        "lr": args.lr,
        "time_seconds": round(elapsed, 1),
        "peak_gpu_gb": round(peak_gb, 2),
        "first_loss": round(losses[0], 4) if losses else None,
        "final_loss": round(losses[-1], 4) if losses else None,
        "avg_loss": round(float(train_result.training_loss), 4),
    }
    metrics_path = MODELS_DIR / f"{args.name}_metrics.json"
    metrics_path.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    print(f"Saved metrics to {metrics_path}")

    if args.export_gguf:
        print(f"\nExporting Q8_0 GGUF to {out_gguf}...")
        model.save_pretrained_gguf(
            str(out_gguf),
            tokenizer,
            quantization_method="q8_0",
        )
        gguf_files = sorted(out_gguf.glob("*.gguf")) + sorted(MODELS_DIR.glob(f"{args.name}_gguf*/*.gguf"))
        print("Exported GGUF files:", [str(p) for p in gguf_files])


if __name__ == "__main__":
    main()
