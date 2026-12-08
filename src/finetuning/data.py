from __future__ import annotations

import gzip
import json
import random
import sys
from pathlib import Path

import torch
from torch.utils.data import DataLoader, Dataset

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "pipeline"))
from export_dataset import record

ANSWER_MARKER = "\n\n### SOLUTION\n"
IGNORE_INDEX = -100


def load_samples(path: Path) -> list[dict]:
    opener = gzip.open if str(path).endswith(".gz") else open
    with opener(path, "rt", encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def split_by_ecosystem(samples: list[dict], validation_share: float = 0.1, test_share: float = 0.2,
                       seed: int = 0) -> dict[str, list[dict]]:
    ecosystems = sorted({sample["ecosystem"] for sample in samples})
    random.Random(seed).shuffle(ecosystems)
    n_test = round(len(ecosystems) * test_share) if test_share > 0 else 0
    n_validation = round(len(ecosystems) * validation_share) if validation_share > 0 else 0
    part = {name: "test" for name in ecosystems[:n_test]}
    part.update({name: "validation" for name in ecosystems[n_test:n_test + n_validation]})
    parts: dict[str, list[dict]] = {"train": [], "validation": [], "test": []}
    for sample in samples:
        parts[part.get(sample["ecosystem"], "train")].append(sample)
    return parts


def split_by_lists(samples: list[dict], ecosystems: dict[str, list[str]]) -> dict[str, list[dict]]:
    part = {name: key for key in ("validation", "test") for name in ecosystems.get(key, [])}
    parts: dict[str, list[dict]] = {"train": [], "validation": [], "test": []}
    for sample in samples:
        parts[part.get(sample["ecosystem"], "train")].append(sample)
    return parts


def parts_from_config(samples: list[dict], config: dict) -> dict[str, list[dict]]:
    if "ecosystems" in config:
        return split_by_lists(samples, config["ecosystems"])
    return split_by_ecosystem(samples, config["validation_share"], config["test_share"], config["seed"])


def prompt_and_answer(sample: dict, target: str = "code", spec_format: str = "compact") -> tuple[str, str]:
    system, user, assistant = (m["content"] for m in record(sample, target, spec_format)["messages"])
    return f"{system}\n\n{user}{ANSWER_MARKER}", assistant


def chat_ids(tokenizer, sample: dict, target: str = "code", spec_format: str = "compact") -> tuple[list[int], list[int]]:
    messages = record(sample, target, spec_format)["messages"]
    options = {"tokenize": True, "enable_thinking": False, "return_dict": False}
    prompt = tokenizer.apply_chat_template(messages[:2], add_generation_prompt=True, **options)
    full = tokenizer.apply_chat_template(messages, **options)
    if full[:len(prompt)] != prompt:
        raise ValueError("chat template does not render the prompt as a prefix of the conversation")
    return prompt, full[len(prompt):]


class CompositionDataset(Dataset):

    def __init__(self, samples: list[dict], tokenizer, target: str = "code", spec_format: str = "compact",
                 max_tokens: int = 12000, chat: bool = False):
        self.examples, self.skipped = [], 0
        bos = [tokenizer.bos_token_id] if tokenizer.bos_token_id is not None else []
        for sample in samples:
            if chat:
                prompt_ids, answer_ids = chat_ids(tokenizer, sample, target, spec_format)
            else:
                prompt, answer = prompt_and_answer(sample, target, spec_format)
                prompt_ids = bos + tokenizer(prompt, add_special_tokens=False)["input_ids"]
                answer_ids = tokenizer(answer, add_special_tokens=False)["input_ids"] + [tokenizer.eos_token_id]
            if len(prompt_ids) + len(answer_ids) > max_tokens:
                self.skipped += 1
                continue
            self.examples.append({"input_ids": prompt_ids + answer_ids,
                                  "labels": [IGNORE_INDEX] * len(prompt_ids) + answer_ids})

    def __len__(self) -> int:
        return len(self.examples)

    def __getitem__(self, index: int) -> dict:
        return self.examples[index]


def collate(pad_token_id: int):
    def collate_batch(batch: list[dict]) -> dict:
        width = max(len(example["input_ids"]) for example in batch)
        input_ids = torch.full((len(batch), width), pad_token_id, dtype=torch.long)
        labels = torch.full((len(batch), width), IGNORE_INDEX, dtype=torch.long)
        attention_mask = torch.zeros((len(batch), width), dtype=torch.long)
        for row, example in enumerate(batch):
            length = len(example["input_ids"])
            input_ids[row, :length] = torch.tensor(example["input_ids"])
            labels[row, :length] = torch.tensor(example["labels"])
            attention_mask[row, :length] = 1
        return {"input_ids": input_ids, "attention_mask": attention_mask, "labels": labels}
    return collate_batch


def make_dataloaders(path: Path, tokenizer, batch_size: int = 1, target: str = "code",
                     spec_format: str = "compact", max_tokens: int = 12000, validation_share: float = 0.1,
                     test_share: float = 0.2, seed: int = 0, chat: bool = False,
                     fixed: dict[str, list[str]] | None = None) -> tuple[DataLoader, DataLoader, dict]:
    samples = load_samples(path)
    parts = split_by_lists(samples, fixed) if fixed else split_by_ecosystem(samples, validation_share, test_share, seed)
    train = CompositionDataset(parts["train"], tokenizer, target, spec_format, max_tokens, chat)
    validation = CompositionDataset(parts["validation"], tokenizer, target, spec_format, max_tokens, chat)
    pad = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id
    generator = torch.Generator().manual_seed(seed)
    train_dataloader = DataLoader(train, shuffle=True, batch_size=batch_size, collate_fn=collate(pad), generator=generator)
    eval_dataloader = DataLoader(validation, batch_size=batch_size, collate_fn=collate(pad))
    return train_dataloader, eval_dataloader, parts
