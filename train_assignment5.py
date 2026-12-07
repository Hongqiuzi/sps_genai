"""Rebuild the Module 9 QA adapter, then post-train it with REINFORCE."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import random
import re

import torch
from torch.nn import functional as F
from peft import LoraConfig, TaskType, get_peft_model
from pyarrow.parquet import ParquetFile

from app.llm_model import (
    BASE_DIR, BASE_ID, BASE_REVISION, BASE_SHA256, PREFIX, QA_ADAPTER, RL_ADAPTER,
    attach_adapter, format_body, generate_qa, load_gpt2, qa_prompt,
)


ROOT = Path(__file__).resolve().parent
RUN_DIR = ROOT / "runs" / "assignment5"
RESULT = ROOT / "assignment5_training_results.json"
NECTAR_SHA = "9aeb6be0cc610492cdcb8b1b02746fc7a04d83265e80469f8f7bfa61ef332fe4"
NECTAR_REVISION = "3c6b4c47fa1cc38869f9f32dce1699f7abad8b06"
SEED = 42
MAX_NEW_TOKENS = 32
SFT_LR = 3e-4
RL_LR = 2e-4
DEMO_QUESTIONS = [
    ("What is the capital of France?", r"\bparis\b"),
    ("How many minutes are in an hour?", r"\b(60|sixty)\b"),
    ("What is the largest planet in our solar system?", r"\bjupiter\b"),
    ("How many sides does a triangle have?", r"\b(3|three)\b"),
    ("Which animal is known for its black and white stripes?", r"\bzebras?\b"),
    ("What gas do humans breathe in to survive?", r"\boxygen\b"),
    ("What do we call water when it freezes?", r"\bice\b"),
    ("Who wrote the play Romeo and Juliet?", r"\bshakespeare\b"),
]


def sha256(path):
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def write_json(path, record):
    temp = path.with_suffix(".json.tmp")
    temp.write_text(json.dumps(record, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temp.replace(path)


def read_nectar(path, tokenizer, train_count, holdout_count):
    parquet = ParquetFile(path)
    rng = random.Random(SEED)
    groups = list(range(parquet.num_row_groups))
    rng.shuffle(groups)
    rows, seen = [], set()
    needed = train_count + 2 * holdout_count
    for batch in parquet.iter_batches(
        batch_size=512, row_groups=groups, columns=["prompt", "answers", "turns", "good_natured"],
    ):
        part = batch.to_pylist()
        rng.shuffle(part)
        for row in part:
            if row["turns"] != 1 or not row["good_natured"] or not row["answers"]:
                continue
            match = re.fullmatch(r"\s*Human:\s*(.*?)\s*Assistant:\s*", row["prompt"], re.S)
            if not match or "?" not in match[1]:
                continue
            question = " ".join(match[1].split())
            key = question.casefold()
            answer = min(row["answers"], key=lambda item: item["rank"])["answer"].strip()
            if key in seen or not answer or len(question) > 240 or len(answer) > 420:
                continue
            prompt_ids = tokenizer.encode(qa_prompt(question), add_special_tokens=False)
            answer_ids = tokenizer.encode(" " + answer, add_special_tokens=False) + [tokenizer.eos_token_id]
            if len(prompt_ids) > 56 or len(answer_ids) > 80:
                continue
            seen.add(key)
            rows.append((question, prompt_ids, answer_ids))
            if len(rows) == needed:
                return rows[:train_count], rows[train_count:-holdout_count], rows[-holdout_count:], parquet.metadata.num_rows
    raise RuntimeError(f"Only found {len(rows)} eligible Nectar rows, expected {needed}")


def batches(rows, size):
    for start in range(0, len(rows), size):
        yield rows[start:start + size]


def supervised_batch(rows, eos_id, device):
    width = max(len(prompt) + len(answer) for _, prompt, answer in rows)
    tokens = torch.full((len(rows), width), eos_id, dtype=torch.long)
    mask = torch.zeros_like(tokens)
    labels = torch.full_like(tokens, -100)
    for i, (_, prompt, answer) in enumerate(rows):
        size = len(prompt) + len(answer)
        tokens[i, :size] = torch.tensor(prompt + answer)
        mask[i, :size] = 1
        labels[i, len(prompt):size] = torch.tensor(answer)
    return tokens.to(device), mask.to(device), labels.to(device)


@torch.no_grad()
def validation_nll(model, tokenizer, rows, batch_size):
    model.eval()
    loss_sum = tokens_seen = 0
    for chunk in batches(rows, batch_size):
        x, mask, target = supervised_batch(chunk, tokenizer.eos_token_id, model.device)
        n = int(target.ne(-100).sum())
        loss_sum += n * model(input_ids=x, attention_mask=mask, labels=target, use_cache=False).loss.item()
        tokens_seen += n
    return loss_sum / tokens_seen


def train_qa(model, tokenizer, train, validation, args, data, qa_adapter, sft_record):
    before = validation_nll(model, tokenizer, validation, args.batch_size)
    model = get_peft_model(model, LoraConfig(
        r=8, lora_alpha=16, target_modules=["c_attn", "c_proj"],
        lora_dropout=0.0, fan_in_fan_out=True, task_type=TaskType.CAUSAL_LM,
    ))
    trainable = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(trainable, lr=SFT_LR)
    train = list(train)
    random.Random(SEED).shuffle(train)
    model.train()
    losses = []
    print(f"Module 9 start: {len(train)} train rows, validation NLL {before:.4f}", flush=True)
    for i, chunk in enumerate(batches(train, args.batch_size), start=1):
        x, mask, labels = supervised_batch(chunk, tokenizer.eos_token_id, model.device)
        optimizer.zero_grad(set_to_none=True)
        loss = model(input_ids=x, attention_mask=mask, labels=labels, use_cache=False).loss
        loss.backward()
        torch.nn.utils.clip_grad_norm_(trainable, 1.0, error_if_nonfinite=True)
        optimizer.step()
        losses.append(loss.item())
        if i == 1 or i % 10 == 0:
            print(f"SFT update {i}: loss {losses[-1]:.4f}", flush=True)
    after = validation_nll(model, tokenizer, validation, args.batch_size)
    model.save_pretrained(qa_adapter, safe_serialization=True)
    adapter_parameters, total_parameters = model.get_nb_trainable_parameters()
    record = {
        "data": data, "updates": len(losses), "epochs": 1, "learning_rate": SFT_LR,
        "batch_size": args.batch_size, "answer_nll_before": before, "answer_nll_after": after,
        "base_parameters": total_parameters - adapter_parameters,
        "trainable_parameters": adapter_parameters,
        "adapter_sha256": sha256(qa_adapter / "adapter_model.safetensors"),
        "device": model.device.type, "threads": args.threads,
    }
    write_json(sft_record, record)
    print(f"Module 9 complete: validation NLL {before:.4f} -> {after:.4f}", flush=True)


def format_reward(text, prefix=PREFIX):
    words = text.split()
    matched = 0
    for observed, expected in zip(words, prefix.split()):
        if observed != expected:
            break
        matched += 1
    body = format_body(text, prefix)
    body_words = re.findall(r"\w+", (body if body is not None else text).casefold())
    trigrams = Counter(zip(body_words, body_words[1:], body_words[2:]))
    repetition = bool(trigrams) and max(trigrams.values()) > 1
    single_line_period = text.endswith(".") and "\n" not in text and "\r" not in text
    return 0.35 * matched + 0.4 * single_line_period + 1.5 * (body is not None) - 0.75 * repetition


def sampled_log_probs(model, sequences, prompt_mask, eos_id):
    width = prompt_mask.shape[1]
    actions = sequences[:, width:]
    eos = actions.eq(eos_id).long()
    active = (eos.cumsum(dim=1) - eos).eq(0)
    attention = torch.cat([prompt_mask, active.long()], dim=1)
    positions = (attention.cumsum(dim=1) - 1).masked_fill(attention == 0, 1)
    logits = model(
        input_ids=sequences, attention_mask=attention, position_ids=positions, use_cache=False,
    ).logits[:, width - 1:-1]
    sampled = F.log_softmax(logits, dim=-1).gather(2, actions.unsqueeze(2)).squeeze(2)
    return (sampled * active).sum(dim=1)


def completions(model, tokenizer, questions, seed=None):
    result = []
    devices = [model.device.index] if model.device.type == "cuda" else []
    with torch.random.fork_rng(devices=devices):
        if seed is not None:
            torch.manual_seed(seed)
        for group in batches(questions, 8):
            texts, _, _ = generate_qa(model, tokenizer, group, MAX_NEW_TOKENS, sample=seed is not None)
            result.extend(texts)
    return result


def summarize(texts, prefix=PREFIX):
    return {
        "n": len(texts),
        "prefix": sum(t.startswith(prefix) for t in texts),
        "ends_with_period": sum(t.endswith(".") for t in texts),
        "exact_format": sum(format_body(t, prefix) is not None for t in texts),
        "mean_reward": sum(format_reward(t, prefix) for t in texts) / len(texts),
    }


def validate_policy(model, tokenizer, questions, prefix):
    return {
        "greedy": summarize(completions(model, tokenizer, questions), prefix),
        "sampled": summarize(completions(model, tokenizer, questions, seed=17), prefix),
    }


def train_policy(model, tokenizer, train, validation, steps, rollout_size, prefix, adapter_dir):
    from statistics import mean

    model.eval()
    optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=RL_LR)
    trainable = optimizer.param_groups[0]["params"]
    validation_questions = [row[0] for row in validation]
    train_questions = [row[0] for row in train]
    rng = random.Random(SEED + 1)
    before = validate_policy(model, tokenizer, validation_questions, prefix)
    baseline = before["sampled"]["mean_reward"]
    print(f"RL validation before: {before}", flush=True)
    best_step, best_metric = None, (-1, -1, float("-inf"))
    rewards, history = [], []
    for step in range(1, steps + 1):
        questions = rng.sample(train_questions, rollout_size)
        texts, prompt_mask, sequences = generate_qa(
            model, tokenizer, questions, MAX_NEW_TOKENS, sample=True,
        )
        values = torch.tensor([format_reward(text, prefix) for text in texts], device=model.device)
        optimizer.zero_grad(set_to_none=True)
        log_probs = sampled_log_probs(model, sequences, prompt_mask, tokenizer.eos_token_id)
        # The earlier batches supply a baseline independent of the current sampled tokens.
        loss = -((values - baseline) * log_probs).mean()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(trainable, 1.0, error_if_nonfinite=True)
        optimizer.step()
        reward = values.mean().item()
        baseline = 0.9 * baseline + 0.1 * reward
        rewards.append(reward)
        if step == 1 or step % 8 == 0:
            print(f"RL update {step}: mean reward {mean(rewards[-8:]):.3f}", flush=True)
        if step % 24 == 0 or step == steps:
            scores = validate_policy(model, tokenizer, validation_questions, prefix)
            print(f"RL validation {step}: {scores}", flush=True)
            history.append({"update": step, "mean_recent_train_reward": mean(rewards[-24:]), **scores})
            criterion = (
                scores["greedy"]["exact_format"], scores["sampled"]["exact_format"],
                scores["sampled"]["mean_reward"],
            )
            if criterion > best_metric:
                best_step, best_metric = step, criterion
                model.save_pretrained(adapter_dir, safe_serialization=True)
    return before, history, best_step, rewards


def final_evaluation(base_dir, test, device, qa_adapter, rl_adapter, prefix):
    base, tokenizer = load_gpt2(base_dir)
    model = attach_adapter(base, rl_adapter).to(device).eval()
    model.load_adapter(qa_adapter, adapter_name="qa", is_trainable=False)
    questions = [row[0] for row in test]
    demo_questions = [question for question, _ in DEMO_QUESTIONS]
    result = {}
    for stage, adapter in [("sft", "qa"), ("rl", "default")]:
        model.set_adapter(adapter)
        greedy = completions(model, tokenizer, questions)
        sampled = [text for seed in (42, 2026) for text in completions(model, tokenizer, questions, seed)]
        demos = completions(model, tokenizer, demo_questions)
        result[stage] = {
            "greedy": summarize(greedy, prefix), "sampled": summarize(sampled, prefix),
            "demo": [{
                "question": question, "response": text,
                "keyword_match": re.search(pattern, format_body(text, prefix) or text, re.I) is not None,
                "format_ok": format_body(text, prefix) is not None,
            } for (question, pattern), text in zip(DEMO_QUESTIONS, demos)],
        }
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--nectar", required=True, type=Path)
    parser.add_argument("--base-dir", type=Path, default=BASE_DIR)
    parser.add_argument("--stage", choices=["sft", "rl", "all"], default="all")
    parser.add_argument("--initial-rl-adapter", type=Path)
    parser.add_argument("--output-dir", type=Path, default=RUN_DIR, help="Where to save new training outputs")
    parser.add_argument("--opening", choices=[PREFIX.strip(), "The answer is"], default=PREFIX.strip())
    parser.add_argument("--train-count", type=int, default=640)
    parser.add_argument("--holdout-count", type=int, default=40)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--rl-steps", type=int, default=40)
    parser.add_argument("--rollout-size", type=int, default=8)
    parser.add_argument("--threads", type=int, default=6)
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    args = parser.parse_args()
    if min(args.batch_size, args.rl_steps, args.threads, args.holdout_count, args.rollout_size) < 1:
        parser.error("Counts must be positive")
    if args.train_count < args.rollout_size:
        parser.error("Train count must be at least the rollout batch size")
    if args.initial_rl_adapter and args.stage != "rl":
        parser.error("Use --stage rl to continue a saved policy")

    output = args.output_dir.resolve()
    models = QA_ADAPTER.parent.resolve()
    prefix = args.opening + " "
    qa_adapter = output / QA_ADAPTER.name
    rl_adapter = output / ("gpt2-rl-start" if prefix != PREFIX else RL_ADAPTER.name)
    if any(path.resolve().is_relative_to(models) for path in (output, qa_adapter, rl_adapter)):
        parser.error("Write training outputs outside the submitted models directory")
    if args.initial_rl_adapter and args.initial_rl_adapter.resolve() == rl_adapter.resolve():
        parser.error("Choose a separate directory for the new policy")
    sft_record = output / "sft.json"

    torch.set_num_threads(args.threads)
    torch.manual_seed(SEED)
    if sha256(args.nectar) != NECTAR_SHA or sha256(args.base_dir / "model.safetensors") != BASE_SHA256:
        raise ValueError("Use the pinned GPT-2 and Nectar sources listed in the README")
    output.mkdir(parents=True, exist_ok=True)
    base, tokenizer = load_gpt2(args.base_dir)
    train, validation, test, total_rows = read_nectar(
        args.nectar, tokenizer, args.train_count, args.holdout_count,
    )
    data = {
        "dataset": "berkeley-nest/Nectar", "revision": NECTAR_REVISION, "sha256": NECTAR_SHA,
        "source_rows": total_rows, "train": len(train), "validation": len(validation),
        "test": len(test), "split_seed": SEED,
        "split_sha256": hashlib.sha256(json.dumps([train, validation, test]).encode()).hexdigest(),
    }
    if args.stage in ("sft", "all"):
        train_qa(base.to(args.device), tokenizer, train, validation, args, data, qa_adapter, sft_record)
        if args.stage == "sft":
            return
        base, tokenizer = load_gpt2(args.base_dir)
    if qa_adapter.exists():
        sft = json.loads(sft_record.read_text(encoding="utf-8"))
    else:
        qa_adapter = QA_ADAPTER
        sft = json.loads(RESULT.read_text(encoding="utf-8"))["sft"]
    parent_sha = sha256(qa_adapter / "adapter_model.safetensors")
    if sft["adapter_sha256"] != parent_sha or sft["data"] != data:
        raise ValueError("The RL stage must use the checkpoint and split recorded by the QA stage")

    initial = args.initial_rl_adapter or qa_adapter
    starting_policy = None
    if args.initial_rl_adapter:
        starting_policy = json.loads((initial / "provenance.json").read_text(encoding="utf-8"))
        if (starting_policy["qa_sha256"] != parent_sha or
                starting_policy["adapter_sha256"] != sha256(initial / "adapter_model.safetensors")):
            raise ValueError("The saved RL policy must descend from the recorded QA adapter")
    torch.manual_seed(SEED + 1)
    policy = attach_adapter(base, initial, trainable=True).to(args.device)
    before, history, best_step, rewards = train_policy(
        policy, tokenizer, train, validation, args.rl_steps, args.rollout_size, prefix, rl_adapter,
    )
    del policy, base
    adapter_sha = sha256(rl_adapter / "adapter_model.safetensors")
    write_json(rl_adapter / "provenance.json", {
        "format": prefix + "<body>.", "updates": args.rl_steps, "selected_update": best_step,
        "qa_sha256": parent_sha, "adapter_sha256": adapter_sha,
        "validation_at_selection": next(row for row in history if row["update"] == best_step),
        "last_validation": history[-1],
    })
    evaluation = final_evaluation(args.base_dir, test, args.device, qa_adapter, rl_adapter, prefix)
    record = {
        "base_model": BASE_ID, "base_revision": BASE_REVISION, "base_sha256": BASE_SHA256,
        "format": prefix + "<body>.",
        "max_new_tokens": MAX_NEW_TOKENS, "sft": sft,
        "rl": {
            "algorithm": "REINFORCE", "updates": args.rl_steps, "rollout_size": args.rollout_size,
            "selected_update": best_step, "learning_rate": RL_LR, "device": args.device,
            "threads": args.threads,
            "parent_adapter_sha256": parent_sha, "adapter_sha256": adapter_sha,
            "starting_policy": starting_policy, "validation_before_whole_reply": before,
            "validation_history": history, "train_rewards": rewards,
        },
        "test": evaluation,
    }
    write_json(output / f"{rl_adapter.name}-results.json", record)
    print("Held-out greedy:", {stage: scores["greedy"] for stage, scores in evaluation.items()}, flush=True)
    print("Held-out sampled:", {stage: scores["sampled"] for stage, scores in evaluation.items()}, flush=True)


if __name__ == "__main__":
    main()
