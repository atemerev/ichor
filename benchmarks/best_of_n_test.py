#!/usr/bin/env python3
"""Test best-of-N sampling and self-consistency on Frontier v2 problems."""
import json, requests, sys, time
from concurrent.futures import ThreadPoolExecutor, as_completed

BASE_URL = "http://127.0.0.1:30000/v1"
MODEL = "qwen4-35b-a3b-uncensored-deccp"

def call_llm(prompt, temperature=0.7, max_tokens=2048):
    resp = requests.post(f"{BASE_URL}/chat/completions", json={
        "model": MODEL,
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": max_tokens,
        "temperature": temperature,
        "top_p": 0.95,
    }, timeout=120)
    return resp.json()["choices"][0]["message"]["content"]

def best_of_n(problem_prompt, answer_extractor, n=8, temperature=0.8):
    """Generate N samples and pick the most common/most confident answer."""
    prompts = [problem_prompt] * n
    with ThreadPoolExecutor(max_workers=4) as ex:
        futures = [ex.submit(call_llm, problem_prompt, temperature=temperature) for _ in range(n)]
        responses = [f.result() for f in as_completed(futures)]
    
    # Extract answers and vote
    answers = []
    for resp in responses:
        try:
            ans = answer_extractor(resp)
            if ans is not None:
                answers.append(str(ans).strip())
        except Exception:
            pass
    
    if not answers:
        return None, 0.0
    
    # Majority vote
    from collections import Counter
    vote = Counter(answers)
    best_ans, best_count = vote.most_common(1)[0]
    confidence = best_count / len(answers)
    return best_ans, confidence

def extract_boxed(text):
    """Extract \\boxed{...} answer."""
    import re
    matches = re.findall(r'\\boxed\{([^}]+)\}', text)
    return matches[-1] if matches else None

def extract_number(text):
    """Extract final numerical answer."""
    import re
    # Look for patterns like "Answer: 42" or "= 42"
    matches = re.findall(r'(?:Answer|answer|result|equals?)[:\s]*([-+]?\d[\d,]*\.?\d*)', text)
    if matches:
        return matches[-1].replace(',', '')
    # Fallback: last number in text
    nums = re.findall(r'[-+]?\d[\d,]*\.?\d*', text)
    return nums[-1] if nums else None

# Test on a few hard problems
test_problems = [
    ("Olympiad Math", "What is the sum of all positive integers n such that n^2 + 2n + 1 is a perfect square? Prove your answer."),
    ("Hard Reasoning", "A farmer has 17 sheep. All but 9 die. How many sheep are left? Explain step by step."),
    ("Coding", "Write a Python function that finds the longest palindromic substring in a string. Include test cases."),
    ("Science", "Explain why the sky is blue using Rayleigh scattering. Include the mathematical formula."),
]

print("=== Best-of-N Self-Consistency Test ===\n")
for category, problem in test_problems:
    t0 = time.time()
    ans, conf = best_of_n(problem, extract_number, n=8, temperature=0.8)
    elapsed = time.time() - t0
    print(f"[{category}] Answer: {ans} | Confidence: {conf:.2f} | Time: {elapsed:.1f}s")

print("\n=== Done ===")
