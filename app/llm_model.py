from functools import lru_cache
import hashlib
from pathlib import Path
import re

import torch


MODELS = Path(__file__).resolve().parents[1] / "models"
BASE_DIR = MODELS / "gpt2-base"
QA_ADAPTER = MODELS / "gpt2-qa"
RL_ADAPTER = MODELS / "gpt2-rl"
BASE_ID = "openai-community/gpt2"
BASE_REVISION = "607a30d783dfa663caf39e06633721c8d4cfcd7e"
BASE_SHA256 = "248dfc3911869ec493c76e65bf2fcf7f615828b0254c12b473182f0f81d3a707"
BASE_FILES = [
    "config.json", "generation_config.json", "tokenizer.json",
    "tokenizer_config.json", "vocab.json", "merges.txt", "model.safetensors", "LICENSE",
]
PREFIX = "The "
RESPONSE = re.compile(re.escape(PREFIX) + r"(\S[^\r\n]*?)\.")


def qa_prompt(question):
    return f"Human: {question.strip()}\n\nAssistant:"


def format_body(text):
    match = RESPONSE.fullmatch(text.strip())
    if match and re.search(r"[A-Za-z0-9]", match[1]):
        return match[1]
    return None


def load_gpt2(base_dir=BASE_DIR):
    from transformers import AutoModelForCausalLM, AutoTokenizer

    if not (base_dir / "model.safetensors").is_file():
        raise FileNotFoundError(f"GPT-2 base weights are missing from {base_dir}")
    tokenizer = AutoTokenizer.from_pretrained(
        base_dir, local_files_only=True, padding_side="left",
    )
    tokenizer.pad_token = tokenizer.eos_token
    model = AutoModelForCausalLM.from_pretrained(
        base_dir, local_files_only=True, use_safetensors=True,
    )
    model.name_or_path = BASE_ID
    model.config.name_or_path = BASE_ID
    return model, tokenizer


def attach_adapter(model, path, trainable=False):
    from peft import PeftModel

    if not all((path / name).is_file() for name in ("adapter_config.json", "adapter_model.safetensors")):
        raise FileNotFoundError(f"Trained GPT-2 adapter is missing from {path}")
    return PeftModel.from_pretrained(model, path, is_trainable=trainable, local_files_only=True)


@lru_cache(maxsize=1)
def load_reasoning_model():
    if not (RL_ADAPTER / "adapter_model.safetensors").is_file():
        raise FileNotFoundError("The reinforcement learning adapter is missing.")
    model, tokenizer = load_gpt2()
    return attach_adapter(model, RL_ADAPTER).eval(), tokenizer


@torch.no_grad()
def generate_qa(model, tokenizer, questions, max_new_tokens, sample=False):
    inputs = tokenizer(
        [qa_prompt(question) for question in questions], padding=True,
        return_tensors="pt", add_special_tokens=False,
    ).to(model.device)
    prompt_width = inputs.input_ids.shape[1]
    if prompt_width + max_new_tokens > model.config.n_positions:
        raise ValueError("The question is too long for GPT-2's context window.")
    sample_options = {"temperature": 1.0, "top_k": 0, "top_p": 1.0} if sample else {}
    sequences = model.generate(
        **inputs, do_sample=sample, max_new_tokens=max_new_tokens,
        pad_token_id=tokenizer.eos_token_id, use_cache=True, **sample_options,
    )
    # Decode completion tokens only. The prompt and the format check are never sent back as text.
    texts = tokenizer.batch_decode(
        sequences[:, prompt_width:], skip_special_tokens=True, clean_up_tokenization_spaces=False,
    )
    return [text.strip() for text in texts], inputs.attention_mask, sequences


if __name__ == "__main__":
    from huggingface_hub import snapshot_download

    snapshot_download(
        repo_id=BASE_ID, revision=BASE_REVISION, allow_patterns=BASE_FILES, local_dir=BASE_DIR,
    )
    with (BASE_DIR / "model.safetensors").open("rb") as file:
        if hashlib.file_digest(file, "sha256").hexdigest() != BASE_SHA256:
            raise ValueError("Unexpected GPT-2 base weights")
