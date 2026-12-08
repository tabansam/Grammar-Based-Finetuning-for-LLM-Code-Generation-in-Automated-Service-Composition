import sys
from pathlib import Path

import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src" / "finetuning"))
from peft import LoraConfig, get_peft_model

from train import LORA_EXCLUDE, LORA_TARGETS, load_model

MODEL = "google/gemma-4-E4B"


def step(model, length: int, answer_logits_only: bool) -> str:
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    ids = torch.randint(1000, 200000, (1, length), device="cuda")
    labels = ids.clone()
    start = int(length * 0.85)
    labels[:, :start] = -100
    try:
        if answer_logits_only:
            keep = length - start + 1
            logits = model(input_ids=ids, attention_mask=torch.ones_like(ids), logits_to_keep=keep).logits
            loss = F.cross_entropy(logits[:, :-1].float().flatten(0, 1), labels[:, -keep + 1:].flatten())
        else:
            loss = model(input_ids=ids, attention_mask=torch.ones_like(ids), labels=labels).loss
        loss.backward()
        return f"{torch.cuda.max_memory_allocated() / 1e9:.1f} GB"
    except torch.OutOfMemoryError:
        return "OOM"
    finally:
        model.zero_grad(set_to_none=True)


def main() -> None:
    model = load_model(MODEL)
    print(f"weights loaded: {torch.cuda.memory_allocated() / 1e9:.1f} GB")
    model.gradient_checkpointing_enable()
    model.config.use_cache = False
    model = get_peft_model(model, LoraConfig(r=16, lora_alpha=32, lora_dropout=0.05, target_modules=LORA_TARGETS,
                                             exclude_modules=LORA_EXCLUDE, task_type="CAUSAL_LM"))
    model.train()
    for length in [2000, 4000, 7300]:
        print(f"len {length:>6} full logits:     {step(model, length, False)}", flush=True)
    for length in [4000, 7300, 10400, 12000]:
        print(f"len {length:>6} solution logits: {step(model, length, True)}", flush=True)


if __name__ == "__main__":
    main()
