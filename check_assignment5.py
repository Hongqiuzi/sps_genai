"""Verify the submitted adapters and exercise the text generation endpoint."""
import argparse
import hashlib
import json
from pathlib import Path
import re
import urllib.error
import urllib.request


ROOT = Path(__file__).resolve().parent
ROUTE = "/generate_with_llm"


def http_post(base, payload):
    request = urllib.request.Request(
        base + ROUTE, data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json"},
    )
    try:
        with urllib.request.urlopen(request, timeout=120) as response:
            return response.status, json.load(response)
    except urllib.error.HTTPError as error:
        return error.code, json.load(error)


def test_generation(post, record):
    prefix, _, ending = record["format"].partition("<body>")
    assert prefix and ending == "."
    demos = record["test"]["rl"]["demo"]
    assert len(demos) == 8
    for i, demo in enumerate(demos):
        payload = {"start_word": demo["question"], "length": record["max_new_tokens"]}
        status, result = post(payload)
        assert status == 200, result
        text = result["generated_text"]
        body = text[len(prefix):-len(ending)]
        matches = (
            text.startswith(prefix) and text.endswith(ending)
            and re.fullmatch(r"\S[^\r\n]*", body) is not None
            and re.search(r"[A-Za-z0-9]", body) is not None
        )
        assert result["format_ok"] is matches, result
        assert matches == demo["format_ok"], (demo["question"], result)
        if i == 0:
            assert post(payload) == (status, result)
        print(json.dumps({"question": demo["question"], **result}))
    status, result = post({"start_word": demos[0]["question"], "length": 1})
    assert status == 200 and result["format_ok"] is False, result
    for invalid in ({"start_word": "  "}, {"start_word": "Question?", "length": 0},
                    {"start_word": "Question?", "length": 65}):
        assert post(invalid)[0] == 422


def recheck_holdout(nectar, record):
    import torch

    from app.llm_model import BASE_DIR, QA_ADAPTER, RL_ADAPTER, attach_adapter, format_body, generate_qa, load_gpt2
    from train_assignment5 import batches, read_nectar, sha256, summarize

    torch.set_num_threads(4)
    data = record["sft"]["data"]
    assert sha256(nectar) == data["sha256"]
    assert sha256(BASE_DIR / "model.safetensors") == record["base_sha256"]
    base, tokenizer = load_gpt2()
    train, validation, test, _ = read_nectar(nectar, tokenizer, data["train"], data["test"])
    assert hashlib.sha256(json.dumps([train, validation, test]).encode()).hexdigest() == data["split_sha256"]
    bigger_train, bigger_val, bigger_test, _ = read_nectar(nectar, tokenizer, data["train"], data["test"] + 20)
    previous = train + validation + test
    extended = bigger_train + bigger_val + bigger_test
    assert extended[:len(previous)] == previous
    fresh = extended[len(previous):]
    assert len(fresh) == 40

    model = attach_adapter(base, RL_ADAPTER).eval()
    model.load_adapter(QA_ADAPTER, adapter_name="qa", is_trainable=False)
    result = {
        "split_sha256": data["split_sha256"],
        "extra_prompts_sha256": hashlib.sha256(json.dumps(fresh).encode()).hexdigest(),
        "checkpoints": {stage: record[stage]["adapter_sha256"] for stage in ("sft", "rl")},
        "recheck": {},
    }
    for stage, adapter in (("sft", "qa"), ("rl", "default")):
        model.set_adapter(adapter)
        result["recheck"][stage] = {}
        for name, rows, cap in (("original_32", test, 32), ("original_64", test, 64), ("fresh_32", fresh, 32)):
            texts, eos = [], 0
            for batch in batches([row[0] for row in rows], 8):
                replies, mask, sequence = generate_qa(model, tokenizer, batch, cap)
                eos += int(sequence[:, mask.shape[1]:].eq(tokenizer.eos_token_id).any(dim=1).sum())
                texts.extend(replies)
            repeat = 0
            for text in texts:
                words = re.findall(r"\w+", (format_body(text) or text).casefold())
                trigrams = list(zip(words, words[1:], words[2:]))
                repeat += len(trigrams) > len(set(trigrams))
            result["recheck"][stage][name] = {
                **summarize(texts), "eos": eos, "repeated_trigram": repeat, "distinct_replies": len(set(texts)),
            }
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--url")
    mode.add_argument("--recheck-nectar", type=Path)
    parser.add_argument("--empty-url")
    args = parser.parse_args()

    record = json.loads((ROOT / "assignment5_training_results.json").read_text())
    for stage, folder in (("sft", "gpt2-qa"), ("rl", "gpt2-rl")):
        adapter = ROOT / "models" / folder / "adapter_model.safetensors"
        with adapter.open("rb") as file:
            assert hashlib.file_digest(file, "sha256").hexdigest() == record[stage]["adapter_sha256"]
    assert record["rl"]["parent_adapter_sha256"] == record["sft"]["adapter_sha256"]
    assert record["rl"]["adapter_sha256"] != record["sft"]["adapter_sha256"]
    if record["rl"].get("starting_policy"):
        start = record["rl"]["starting_policy"]
        with (ROOT / "models" / "gpt2-rl-start" / "adapter_model.safetensors").open("rb") as file:
            assert hashlib.file_digest(file, "sha256").hexdigest() == start["adapter_sha256"]
        assert start["qa_sha256"] == record["sft"]["adapter_sha256"]
    assert 0 < record["rl"]["selected_update"] <= record["rl"]["updates"]

    if args.recheck_nectar:
        print(json.dumps(recheck_holdout(args.recheck_nectar, record), indent=2))
        return

    if args.url:
        test_generation(lambda payload: http_post(args.url, payload), record)
        if args.empty_url:
            assert http_post(args.empty_url, {"start_word": "What is the capital of France?"})[0] == 503
    else:
        from unittest.mock import patch

        from fastapi.testclient import TestClient
        import torch

        from app.llm_model import generate_qa, load_reasoning_model
        from app.main import app

        torch.set_num_threads(4)
        model, tokenizer = load_reasoning_model()
        with TestClient(app) as client:
            def post(payload):
                response = client.post(ROUTE, json=payload)
                return response.status_code, response.json()

            test_generation(post, record)
            question = record["test"]["rl"]["demo"][0]["question"]
            texts, _, _ = generate_qa(model, tokenizer, [question], record["max_new_tokens"])
            assert post({"start_word": question, "length": record["max_new_tokens"]})[1]["generated_text"] == texts[0]
            missing = ROOT / "models" / "missing-for-check"
            assert not missing.exists()
            with patch("app.llm_model.RL_ADAPTER", missing):
                load_reasoning_model.cache_clear()
                assert post({"start_word": question})[0] == 503
            assert client.post("/generate", json={"start_word": "we", "length": 5}).status_code == 200
    print("Assignment 5 adapter, inference and API checks passed")


if __name__ == "__main__":
    main()
