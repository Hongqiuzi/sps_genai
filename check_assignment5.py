"""Verify the submitted adapters and exercise the text generation endpoint."""
import argparse
import hashlib
import json
from pathlib import Path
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
    demos = [demo for demo in record["test"]["rl"]["demo"] if demo["format_ok"]]
    assert len(demos) >= 2, "Two saved demonstrations must satisfy the target format"
    for demo in demos[:2]:
        payload = {"start_word": demo["question"], "length": record["max_new_tokens"]}
        status, result = post(payload)
        assert status == 200, result
        text = result["generated_text"]
        assert text.startswith(prefix) and text.endswith(ending) and "\n" not in text, result
        assert result["format_ok"] is True
        assert post(payload) == (status, result)
        print(json.dumps({"question": demo["question"], **result}))
    for invalid in ({"start_word": "  "}, {"start_word": "Question?", "length": 0},
                    {"start_word": "Question?", "length": 65}):
        assert post(invalid)[0] == 422


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url")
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
