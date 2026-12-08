from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import torch
import torch.nn.functional as F
from torch.optim import AdamW
from tqdm.auto import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer, get_scheduler

from data import IGNORE_INDEX, make_dataloaders

LORA_TARGETS = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]
LORA_EXCLUDE = r".*(vision_tower|audio_tower).*"


def load_model(name: str, four_bit: bool = False):
    options = {"dtype": torch.bfloat16 if torch.cuda.is_available() else torch.float32}
    if torch.cuda.is_available():
        options["device_map"] = "auto"
    if four_bit:
        from transformers import BitsAndBytesConfig
        options["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=torch.bfloat16)
    return AutoModelForCausalLM.from_pretrained(name, **options)


def solution_loss(model, batch: dict) -> torch.Tensor:
    labels = batch["labels"]
    start = max(int((labels != IGNORE_INDEX).any(dim=0).nonzero()[0]), 1)
    keep = labels.shape[1] - start + 1
    logits = model(input_ids=batch["input_ids"], attention_mask=batch["attention_mask"], logits_to_keep=keep).logits
    return F.cross_entropy(logits[:, :-1].float().flatten(0, 1), labels[:, start:].flatten(), ignore_index=IGNORE_INDEX)


@torch.no_grad()
def evaluation_loss(model, dataloader) -> float:
    model.eval()
    losses = [solution_loss(model, {k: v.to(model.device) for k, v in batch.items()}).item() for batch in dataloader]
    model.train()
    return sum(losses) / len(losses) if losses else float("nan")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--model", default="google/gemma-4-E4B")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--target", choices=["code", "sequence"], default="code")
    parser.add_argument("--spec-format", choices=["compact", "json"], default="compact")
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--accumulation", type=int, default=8, help="batches per optimizer step")
    parser.add_argument("--lr", type=float, default=None, help="default: 2e-4 with LoRA, 1e-5 with --full")
    parser.add_argument("--warmup", type=float, default=0.05, help="share of optimizer steps used for warm-up")
    parser.add_argument("--max-tokens", type=int, default=12000, help="longer samples are left out")
    parser.add_argument("--validation-share", type=float, default=0.1)
    parser.add_argument("--test-share", type=float, default=0.2)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--full", action="store_true", help="update all weights instead of LoRA adapters")
    parser.add_argument("--lora-rank", type=int, default=16)
    parser.add_argument("--four-bit", action="store_true", help="load the base model 4-bit quantized (QLoRA)")
    parser.add_argument("--no-checkpointing", action="store_true", help="disable gradient checkpointing")
    parser.add_argument("--split-from", type=Path, metavar="TRAINING_CONFIG",
                        help="keep the validation and test ecosystems of an earlier run (its training_config.json); "
                             "all other ecosystems of --data are used for training")
    parser.add_argument("--chat", action="store_true",
                        help="render examples with the model's chat template (for instruction-tuned models)")
    parser.add_argument("--limit", type=int, default=0,
                        help="use only the first n training and validation samples (quick test run)")
    args = parser.parse_args()
    torch.manual_seed(args.seed)
    args.out.mkdir(parents=True, exist_ok=True)
    learning_rate = args.lr or (1e-5 if args.full else 2e-4)

    tokenizer = AutoTokenizer.from_pretrained(args.model)
    train_dataloader, eval_dataloader, parts = make_dataloaders(
        args.data, tokenizer, args.batch_size, args.target, args.spec_format, args.max_tokens,
        args.validation_share, args.test_share, args.seed, args.chat,
        json.loads(args.split_from.read_text())["ecosystems"] if args.split_from else None)
    if args.limit:
        for dataloader in (train_dataloader, eval_dataloader):
            dataloader.dataset.examples = dataloader.dataset.examples[:args.limit]
    print({name: len(samples) for name, samples in parts.items()},
          f"skipped as too long: {train_dataloader.dataset.skipped + eval_dataloader.dataset.skipped}")

    model = load_model(args.model, args.four_bit)
    if not args.no_checkpointing:
        model.gradient_checkpointing_enable()
        model.config.use_cache = False
    if not args.full:
        from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
        if args.four_bit:
            model = prepare_model_for_kbit_training(model)
        model = get_peft_model(model, LoraConfig(r=args.lora_rank, lora_alpha=2 * args.lora_rank, lora_dropout=0.05,
                                                 target_modules=LORA_TARGETS, exclude_modules=LORA_EXCLUDE,
                                                 task_type="CAUSAL_LM"))
        model.print_trainable_parameters()
    if not torch.cuda.is_available():
        model.to("cpu")

    config = {**{k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()}, "lr": learning_rate,
              "ecosystems": {name: sorted({s["ecosystem"] for s in samples}) for name, samples in parts.items()}}
    (args.out / "training_config.json").write_text(json.dumps(config, indent=1))

    optimizer = AdamW([p for p in model.parameters() if p.requires_grad], lr=learning_rate)
    steps_per_epoch = math.ceil(len(train_dataloader) / args.accumulation)
    num_training_steps = args.epochs * steps_per_epoch
    lr_scheduler = get_scheduler(name="linear", optimizer=optimizer,
                                 num_warmup_steps=int(args.warmup * num_training_steps),
                                 num_training_steps=num_training_steps)

    progress_bar = tqdm(range(num_training_steps))
    history, best = [], float("inf")
    model.train()
    for epoch in range(args.epochs):
        running, seen = 0.0, 0
        for index, batch in enumerate(train_dataloader, start=1):
            batch = {k: v.to(model.device) for k, v in batch.items()}
            loss = solution_loss(model, batch)
            (loss / args.accumulation).backward()
            running, seen = running + loss.item(), seen + 1
            if index % args.accumulation == 0 or index == len(train_dataloader):
                torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], 1.0)
                optimizer.step()
                lr_scheduler.step()
                optimizer.zero_grad()
                progress_bar.update(1)
                progress_bar.set_postfix(loss=f"{running / seen:.4f}")
        entry = {"epoch": epoch + 1, "train_loss": running / max(seen, 1),
                 "validation_loss": evaluation_loss(model, eval_dataloader)}
        history.append(entry)
        print(entry)
        (args.out / "history.json").write_text(json.dumps(history, indent=1))
        if not entry["validation_loss"] > best:
            best = entry["validation_loss"]
            model.save_pretrained(args.out / "model")
            tokenizer.save_pretrained(args.out / "model")
    print(f"saved best model (validation loss {best:.4f}) to {args.out / 'model'}")


if __name__ == "__main__":
    main()
