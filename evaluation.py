# evaluation.py
import os
import argparse
import json
from app_old import retrieve_top_k, build_prompt, call_llm
from openai import OpenAI
from utils import load_pickle
from pathlib import Path
import time

# Simple evaluation harness where we compare answers to expected
# For demo, user provides a JSON file with list of {"q": "...", "a": "..."} items

def load_tests(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))

def simple_score(pred: str, gold: str):
    # Very simple: check if gold string tokens appear in pred
    pred_l = pred.lower()
    gold_l = gold.lower()
    return 1.0 if gold_l in pred_l else 0.0

def run_eval(test_file: str, top_k: int = 4):
    tests = load_tests(test_file)
    results = []
    for t in tests:
        q = t["q"]
        gold = t.get("a", "")
        retrieved = retrieve_top_k(q, top_k)
        prompt = build_prompt(q, retrieved)
        pred = call_llm(prompt)
        score = simple_score(pred, gold)
        results.append({"q": q, "pred": pred, "gold": gold, "score": score})
        print("Q:", q)
        print("PRED:", pred[:300])
        print("GOLD:", gold[:200])
        print("SCORE:", score)
        print("-" * 40)
    avg = sum(r["score"] for r in results) / max(1, len(results))
    print(f"Average score: {avg:.3f}")
    return results

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--tests", default="./sample_tests.json", help="json file with tests")
    parser.add_argument("--top_k", type=int, default=4)
    args = parser.parse_args()
    run_eval(args.tests, args.top_k)
