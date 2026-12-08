import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src" / "finetuning"))
from peft import LoraConfig, get_peft_model
from transformers import AutoTokenizer

from data import make_dataloaders
from train import LORA_EXCLUDE, LORA_TARGETS, load_model, solution_loss

MODEL = "google/gemma-4-E4B"


def main() -> None:
    tokenizer = AutoTokenizer.from_pretrained(MODEL)
    train_dataloader, _, _ = make_dataloaders(ROOT / "data" / "dataset.jsonl.gz", tokenizer, batch_size=1)
    examples = sorted(train_dataloader.dataset.examples, key=lambda e: len(e["input_ids"]))
    collate = train_dataloader.collate_fn
    model = load_model(MODEL)
    model.gradient_checkpointing_enable()
    model.config.use_cache = False
    model = get_peft_model(model, LoraConfig(r=16, lora_alpha=32, lora_dropout=0.05, target_modules=LORA_TARGETS,
                                             exclude_modules=LORA_EXCLUDE, task_type="CAUSAL_LM"))

    model.eval()
    with torch.no_grad():
        batch = {k: v.cuda() for k, v in collate(examples[:2]).items()}
        print(f"HF loss: {model(**batch).loss.item():.5f} | solution_loss: {solution_loss(model, batch).item():.5f}")

    model.train()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    batch = {k: v.cuda() for k, v in collate([examples[-1]]).items()}
    solution_loss(model, batch).backward()
    print(f"longest sample ({batch['input_ids'].shape[1]} tokens): peak {torch.cuda.max_memory_allocated() / 1e9:.1f} GB")


if __name__ == "__main__":
    main()
