from __future__ import annotations

import argparse
import json
import multiprocessing
import re
import statistics
from pathlib import Path

import torch
from tqdm.auto import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer

from data import load_samples, parts_from_config, prompt_and_answer
from check_code import validate_composition
from check_execution import execute_composition
from export_dataset import record


def extract_code(text: str) -> str:
    fenced = re.search(r"```(?:python)?\n(.*?)```", text, re.DOTALL)
    code = fenced.group(1) if fenced else re.sub(r"\n```\s*$", "", text)
    return code.strip() + "\n"


def _execute(code, specs, plan, queue) -> None:
    queue.put(execute_composition(code, specs, plan))


def execute_with_timeout(code: str, specs: dict, plan: dict, seconds: int = 30) -> dict:
    queue = multiprocessing.Queue()
    process = multiprocessing.Process(target=_execute, args=(code, specs, plan, queue))
    process.start()
    try:
        return queue.get(timeout=seconds)
    except Exception:
        return {"passed": False, "errors": ["no result within the time limit"], "calls": []}
    finally:
        process.terminate()
        process.join()


def score_code(answer: str, sample: dict) -> dict:
    code = extract_code(answer)
    static = validate_composition(code, sample["specs"], sample["sequence"])
    execution = execute_with_timeout(code, sample["specs"], sample["plan"]) if static["syntax_valid"] else \
        {"passed": False, "errors": ["syntax error"]}
    return {"syntax_valid": static["syntax_valid"], "structurally_valid": static["structurally_valid"],
            "endpoint_precision": static.get("endpoint_precision", 0.0), "endpoint_recall": static.get("endpoint_recall", 0.0),
            "endpoint_f1": static.get("endpoint_f1", 0.0), "exact_sequence": bool(static.get("exact_sequence")),
            "execution_passed": execution["passed"], "errors": (static["errors"] + execution["errors"])[:5]}


def score_sequence(answer: str, sample: dict) -> dict:
    key = lambda call: (call.get("service"), str(call.get("method", "")).upper(), call.get("path"))
    reference = [key(call) for call in sample["sequence"]]
    try:
        match = re.search(r"\[.*\]", answer, re.DOTALL)
        predicted = [key(call) for call in json.loads(match.group(0))]
    except Exception:
        return {"syntax_valid": False, "endpoint_precision": 0.0, "endpoint_recall": 0.0, "endpoint_f1": 0.0,
                "exact_sequence": False, "errors": ["answer is not a JSON list of calls"]}
    hits = len(set(predicted) & set(reference))
    precision = hits / len(set(predicted)) if predicted else 0.0
    recall = hits / len(set(reference))
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {"syntax_valid": True, "endpoint_precision": precision, "endpoint_recall": recall, "endpoint_f1": f1,
            "exact_sequence": predicted == reference, "errors": []}


def load_generator(name: str, adapter: Path | None = None):
    options = {"dtype": torch.bfloat16, "device_map": "auto"} if torch.cuda.is_available() else {}
    tokenizer = AutoTokenizer.from_pretrained(name)
    model = AutoModelForCausalLM.from_pretrained(name, **options)
    if adapter is not None:
        from peft import PeftModel
        model = PeftModel.from_pretrained(model, adapter)
    model.eval()
    return model, tokenizer


def raw_prompt_ids(tokenizer, prompt: str) -> list[int]:
    bos = [tokenizer.bos_token_id] if tokenizer.bos_token_id is not None else []
    return bos + tokenizer(prompt, add_special_tokens=False)["input_ids"]


def chat_prompt_ids(tokenizer, messages: list[dict], shots: list[list[dict]] = ()) -> list[int]:
    system, user = messages[0], messages[1]
    conversation = [system] + [message for shot in shots for message in shot[1:3]] + [user]
    return tokenizer.apply_chat_template(conversation, add_generation_prompt=True, tokenize=True,
                                         enable_thinking=False, return_dict=False)


@torch.no_grad()
def generate(model, tokenizer, prompt_ids: list[int], max_new_tokens: int) -> str:
    input_ids = torch.tensor([prompt_ids], device=model.device)
    pad = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id
    output = model.generate(input_ids=input_ids, attention_mask=torch.ones_like(input_ids),
                            max_new_tokens=max_new_tokens, do_sample=False, pad_token_id=pad)
    return tokenizer.decode(output[0, input_ids.shape[1]:], skip_special_tokens=True)


def few_shot_examples(config: dict, count: int) -> list[list[dict]]:
    if count <= 0:
        return []
    train = parts_from_config(load_samples(Path(config["data"])), config)["train"]
    shots = [record(sample, config["target"], config["spec_format"])["messages"] for sample in train]
    shots = [messages for messages in shots if "httpx" not in messages[2]["content"]]
    return sorted(shots, key=lambda messages: len(messages[1]["content"]))[:count]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run", type=Path, required=True, help="output directory of train.py")
    parser.add_argument("--base", action="store_true", help="evaluate the base model without fine-tuning")
    parser.add_argument("--instruct", metavar="MODEL", help="evaluate this instruction-tuned model (prompted baseline)")
    parser.add_argument("--shots", type=int, default=1, help="solved training samples in the prompt with --instruct")
    parser.add_argument("--part", choices=["test", "validation"], default="test")
    parser.add_argument("--limit", type=int, default=0, help="evaluate only the first n samples")
    parser.add_argument("--max-new-tokens", type=int, default=1024)
    parser.add_argument("--rescore", action="store_true", help="score the saved answers of this variant again (no generation)")
    args = parser.parse_args()
    config = json.loads((args.run / "training_config.json").read_text())
    samples = parts_from_config(load_samples(Path(config["data"])), config)[args.part]
    samples = samples[:args.limit] if args.limit else samples
    label = "instruct" if args.instruct else "base" if args.base else "finetuned"
    score = score_code if config["target"] == "code" else score_sequence

    if args.rescore:
        by_id = {sample["id"]: sample for sample in samples}
        saved = [json.loads(line) for line in (args.run / f"evaluation_{label}_{args.part}.jsonl").open(encoding="utf-8")]
        rows = [{"id": row["id"], "task_id": row["task_id"], "answer": row["answer"], **score(row["answer"], by_id[row["id"]])}
                for row in tqdm(saved) if row["id"] in by_id]
        write_results(args, config, label, rows)
        return

    if args.instruct:
        model, tokenizer = load_generator(args.instruct)
    elif args.base:
        model, tokenizer = load_generator(config["model"])
    elif config["full"]:
        model, tokenizer = load_generator(str(args.run / "model"))
    else:
        model, tokenizer = load_generator(config["model"], args.run / "model")
    shots = few_shot_examples(config, args.shots) if args.instruct else []
    chat = bool(args.instruct) or config.get("chat", False)

    rows = []
    for sample in tqdm(samples):
        if chat:
            prompt_ids = chat_prompt_ids(tokenizer, record(sample, config["target"], config["spec_format"])["messages"], shots)
        else:
            prompt_ids = raw_prompt_ids(tokenizer, prompt_and_answer(sample, config["target"], config["spec_format"])[0])
        answer = generate(model, tokenizer, prompt_ids, args.max_new_tokens)
        rows.append({"id": sample["id"], "task_id": sample["task_id"], "answer": answer, **score(answer, sample)})
    write_results(args, config, label, rows)


def write_results(args, config: dict, label: str, rows: list[dict]) -> None:
    summary = {"model": args.instruct or config["model"], "variant": label, "part": args.part, "samples": len(rows)}
    if args.instruct:
        summary["shots"] = args.shots
    for name in ("syntax_valid", "structurally_valid", "endpoint_precision", "endpoint_recall", "endpoint_f1",
                 "exact_sequence", "execution_passed"):
        if rows and name in rows[0]:
            summary[name] = round(statistics.mean(float(row[name]) for row in rows), 4)
    (args.run / f"evaluation_{label}_{args.part}.json").write_text(json.dumps(summary, indent=1))
    with (args.run / f"evaluation_{label}_{args.part}.jsonl").open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
