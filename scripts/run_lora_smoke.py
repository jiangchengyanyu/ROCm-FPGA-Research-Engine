"""Remote-only LoRA smoke training for ROCm-FPGA SFT data.

This script assumes the ROCm platform is preconfigured. It does not install
dependencies. If optional training packages are missing, it writes a blocked
summary instead of modifying the environment.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import time
from pathlib import Path
from typing import Any


def read_jsonl(path: Path, limit: int | None = None) -> list[dict[str, Any]]:
    rows = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
                if limit is not None and len(rows) >= limit:
                    break
    return rows


def module_available(name: str) -> bool:
    return importlib.util.find_spec(name) is not None


def write_summary(out_dir: Path, payload: dict[str, Any]) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "lora_smoke_summary.json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    lines = [
        "# LoRA Smoke Training Summary",
        "",
        f"- Status: {payload.get('status')}",
        f"- Model path: `{payload.get('model_path')}`",
        f"- Dataset: `{payload.get('dataset')}`",
        f"- Samples: {payload.get('samples')}",
        f"- Max steps: {payload.get('max_steps')}",
        f"- Elapsed seconds: {payload.get('elapsed_s')}",
        "",
        "## Notes",
        "",
    ]
    notes = payload.get("notes") or []
    lines.extend(f"- {note}" for note in notes)
    if payload.get("error"):
        lines.extend(["", "## Error", "", "```text", str(payload["error"])[-4000:], "```"])
    (out_dir / "lora_smoke_summary.md").write_text("\n".join(lines), encoding="utf-8")


def format_chat(row: dict[str, Any]) -> str:
    parts = []
    for message in row.get("messages", []):
        parts.append(f"<|{message.get('role')}|>\n{message.get('content', '')}")
    return "\n".join(parts)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run a tiny LoRA smoke training job on remote ROCm.")
    parser.add_argument("--model-path", default="/app/agent/models/Qwen2.5-14B-Instruct")
    parser.add_argument("--dataset", default="data/sft/fpga_hls_sft_train.jsonl")
    parser.add_argument("--output-dir", default="benchmark/results/training")
    parser.add_argument("--adapter-dir", default="benchmark/results/training/lora_smoke_adapter")
    parser.add_argument("--samples", type=int, default=32)
    parser.add_argument("--max-steps", type=int, default=5)
    parser.add_argument("--max-length", type=int, default=1024)
    args = parser.parse_args()

    start = time.perf_counter()
    out_dir = Path(args.output_dir)
    payload: dict[str, Any] = {
        "schema": "rocm_fpga_lora_smoke_v1",
        "status": "not_started",
        "model_path": args.model_path,
        "dataset": args.dataset,
        "samples": args.samples,
        "max_steps": args.max_steps,
        "notes": [],
    }

    missing = [name for name in ["torch", "transformers", "peft"] if not module_available(name)]
    if missing:
        payload.update({
            "status": "blocked_missing_dependency",
            "elapsed_s": round(time.perf_counter() - start, 4),
            "notes": [f"Missing optional training package: {name}" for name in missing],
        })
        write_summary(out_dir, payload)
        print(json.dumps(payload, ensure_ascii=False, indent=2))
        return

    model_path = Path(args.model_path)
    dataset_path = Path(args.dataset)
    if not model_path.exists():
        payload.update({
            "status": "blocked_missing_model",
            "elapsed_s": round(time.perf_counter() - start, 4),
            "notes": [f"Model path not found: {model_path}"],
        })
        write_summary(out_dir, payload)
        print(json.dumps(payload, ensure_ascii=False, indent=2))
        return
    if not dataset_path.exists():
        payload.update({
            "status": "blocked_missing_dataset",
            "elapsed_s": round(time.perf_counter() - start, 4),
            "notes": [f"Dataset not found: {dataset_path}"],
        })
        write_summary(out_dir, payload)
        print(json.dumps(payload, ensure_ascii=False, indent=2))
        return

    try:
        import torch
        from peft import LoraConfig, get_peft_model
        from torch.utils.data import Dataset
        from transformers import AutoModelForCausalLM, AutoTokenizer, Trainer, TrainingArguments

        rows = read_jsonl(dataset_path, limit=args.samples)
        tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)
        if tokenizer.pad_token is None:
            tokenizer.pad_token = tokenizer.eos_token

        class ChatDataset(Dataset):
            def __init__(self, samples: list[dict[str, Any]]) -> None:
                self.samples = samples

            def __len__(self) -> int:
                return len(self.samples)

            def __getitem__(self, idx: int) -> dict[str, Any]:
                encoded = tokenizer(
                    format_chat(self.samples[idx]),
                    truncation=True,
                    max_length=args.max_length,
                    padding="max_length",
                    return_tensors="pt",
                )
                input_ids = encoded["input_ids"].squeeze(0)
                attention_mask = encoded["attention_mask"].squeeze(0)
                labels = input_ids.clone()
                labels[attention_mask == 0] = -100
                return {"input_ids": input_ids, "attention_mask": attention_mask, "labels": labels}

        model = AutoModelForCausalLM.from_pretrained(
            model_path,
            torch_dtype=torch.float16,
            device_map="auto",
            trust_remote_code=True,
        )
        lora_cfg = LoraConfig(
            r=8,
            lora_alpha=16,
            lora_dropout=0.05,
            bias="none",
            task_type="CAUSAL_LM",
            target_modules=["q_proj", "k_proj", "v_proj", "o_proj"],
        )
        model = get_peft_model(model, lora_cfg)
        training_args = TrainingArguments(
            output_dir=args.adapter_dir,
            per_device_train_batch_size=1,
            gradient_accumulation_steps=1,
            max_steps=args.max_steps,
            learning_rate=1e-4,
            logging_steps=1,
            save_steps=args.max_steps,
            report_to=[],
        )
        trainer = Trainer(model=model, args=training_args, train_dataset=ChatDataset(rows))
        result = trainer.train()
        model.save_pretrained(args.adapter_dir)
        payload.update({
            "status": "completed",
            "elapsed_s": round(time.perf_counter() - start, 4),
            "train_loss": float(result.training_loss) if result.training_loss is not None else None,
            "adapter_dir": args.adapter_dir,
            "notes": [
                "Tiny LoRA smoke run completed on the remote environment.",
                "This is a feasibility proof, not a full training run.",
            ],
        })
    except Exception as exc:
        payload.update({
            "status": "failed",
            "elapsed_s": round(time.perf_counter() - start, 4),
            "error": repr(exc),
            "notes": ["Training failed; inspect remote logs and dependency versions."],
        })

    write_summary(out_dir, payload)
    print(json.dumps(payload, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
