"""Kaggle (2x T4): certified-consistency scale-up. GEN writes 8 solutions per problem of DATA (MATH-500 or GSM8K test),
graded against gold with math-verify; then two checkers score every solution:
  prm    Math-Shepherd PRM (peiyi9979/math-shepherd-mistral-7b-prm), weakest step
  judge  Qwen2.5-7B-Instruct, P("Yes") to "Is the final answer correct?" (all surface forms of Yes/No summed)
Output /kaggle/working/exp/samples.jsonl: problem_id, k, answer, correct, prm, judge (both = probability correct).
"""
import os
import subprocess
import time

DATA, GEN = "math500", "deepseek-ai/deepseek-math-7b-rl"
OUT = "/kaggle/working/exp"
START = time.time()
os.makedirs(OUT, exist_ok=True)


def sh(cmd):
    print("$", cmd, flush=True)
    if subprocess.run(cmd, shell=True).returncode:
        raise SystemExit("failed: " + cmd)


def log(msg):
    with open(f"{OUT}/run.log", "a") as fh:
        fh.write(f"[+{(time.time() - START) / 60:.1f} min] {msg}\n")
    print(msg, flush=True)


GEN_PY = r'''
import json
from datasets import load_dataset
from math_verify import parse, verify
from vllm import LLM, SamplingParams
if "__DATA__" == "gsm8k":
    ds = load_dataset("openai/gsm8k", "main", split="test")
    items = [{"id": f"gsm8k/{i}", "problem": r["question"], "gold": r["answer"].split("####")[-1].strip().replace(",", "")} for i, r in enumerate(ds)]
else:
    ds = load_dataset("HuggingFaceH4/MATH-500", split="test")
    items = [{"id": r["unique_id"], "problem": r["problem"], "gold": r["answer"]} for r in ds]
tp = 2 if "7b" in "__GEN__".lower() else 1
llm = LLM("__GEN__", dtype="half", gpu_memory_utilization=0.85, max_model_len=2048, seed=0, tensor_parallel_size=tp)
tok = llm.get_tokenizer()
P = [tok.apply_chat_template([{"role": "user", "content": it["problem"] + "\nPlease reason step by step, and put your final answer within \\boxed{}."}], tokenize=False, add_generation_prompt=True) for it in items]
outs = llm.generate(P, SamplingParams(n=8, temperature=0.7, top_p=0.95, max_tokens=1024, seed=0))
with open("/kaggle/working/exp/generations.jsonl", "w") as f:
    for it, o in zip(items, outs):
        gold = parse("$" + it["gold"] + "$")
        for k, c in enumerate(o.outputs):
            pred = parse(c.text)
            f.write(json.dumps({"problem_id": it["id"], "problem": it["problem"], "k": k, "text": c.text,
                                "answer": str(pred[-1]) if pred else None,
                                "correct": bool(pred) and bool(verify(gold, pred))}) + "\n")
'''

PRM_PY = r'''
import json, re, torch
from transformers import AutoModelForCausalLM, AutoTokenizer
M = "peiyi9979/math-shepherd-mistral-7b-prm"
tok = AutoTokenizer.from_pretrained(M); tok.pad_token = tok.pad_token or tok.eos_token; tok.padding_side = "right"
model = AutoModelForCausalLM.from_pretrained(M, torch_dtype=torch.float16, device_map="auto").eval()
good, bad = tok.encode("+ -")[1:]
tag = tok.encode("ки")[-1]
rows = [json.loads(l) for l in open("/kaggle/working/exp/generations.jsonl")]
def steps(text):
    parts = [p.strip().replace("ки", "") for p in re.split(r"\n\s*\n", text) if p.strip()]
    if len(parts) < 2:
        parts = [p.strip().replace("ки", "") for p in text.split("\n") if p.strip()]
    return parts[:40] or [text.strip() or "(empty)"]
with open("/kaggle/working/exp/prm.jsonl", "w") as f:
    for i in range(0, len(rows), 4):
        b = rows[i:i + 4]
        texts = [r["problem"] + " " + "".join(f"Step {j + 1}: {s} ки\n" for j, s in enumerate(steps(r["text"]))) for r in b]
        enc = tok(texts, return_tensors="pt", padding=True, truncation=True, max_length=2048).to(model.device)
        with torch.no_grad():
            p = model(**enc).logits[:, :, [good, bad]].softmax(-1)[:, :, 0]
        for r, ids, pr in zip(b, enc["input_ids"], p):
            s = pr[ids == tag].float().tolist() or [0.0]
            f.write(json.dumps({"problem_id": r["problem_id"], "k": r["k"], "prm": min(s)}) + "\n")
'''

JUDGE_PY = r'''
import json, math
from vllm import LLM, SamplingParams
rows = [json.loads(l) for l in open("/kaggle/working/exp/generations.jsonl")]
llm = LLM("Qwen/Qwen2.5-7B-Instruct", dtype="half", tensor_parallel_size=2, gpu_memory_utilization=0.9, max_model_len=3072, seed=0)
tok = llm.get_tokenizer()
q = "Problem:\n{p}\n\nProposed solution:\n{s}\n\nIs the final answer of the proposed solution correct? Answer with only Yes or No."
P = [tok.apply_chat_template([{"role": "user", "content": q.format(p=r["problem"], s=r["text"][-6000:])}], tokenize=False, add_generation_prompt=True) for r in rows]
outs = llm.generate(P, SamplingParams(max_tokens=1, temperature=0, logprobs=20))
with open("/kaggle/working/exp/judge.jsonl", "w") as f:
    for r, o in zip(rows, outs):
        y = n = 1e-12
        for v in o.outputs[0].logprobs[0].values():
            t = v.decoded_token.strip().lower()
            y += math.exp(v.logprob) if t == "yes" else 0.0
            n += math.exp(v.logprob) if t == "no" else 0.0
        f.write(json.dumps({"problem_id": r["problem_id"], "k": r["k"], "judge": y / (y + n)}) + "\n")
'''

MERGE_PY = r'''
import json
g = [json.loads(l) for l in open("/kaggle/working/exp/generations.jsonl")]
def load(name, key):
    try:
        return {(r["problem_id"], r["k"]): r[key] for r in map(json.loads, open(f"/kaggle/working/exp/{name}.jsonl"))}
    except FileNotFoundError:
        return {}
prm, judge = load("prm", "prm"), load("judge", "judge")
with open("/kaggle/working/exp/samples.jsonl", "w") as f:
    for r in g:
        key = (r["problem_id"], r["k"])
        f.write(json.dumps({"problem_id": r["problem_id"], "k": r["k"], "answer": r["answer"], "correct": r["correct"],
                            "prm": prm.get(key), "judge": judge.get(key), "text": r["text"][:2000]}) + "\n")
'''

if __name__ == "__main__":
    sh("pip install -q vllm 'math-verify[antlr4_13_2]' 2>&1 | tail -n 3")
    sh("pip uninstall -y -q torchaudio || true")
    sub = lambda s: s.replace("__DATA__", DATA).replace("__GEN__", GEN)  # noqa: E731
    for name, code in (("gen", GEN_PY), ("judge", JUDGE_PY), ("prm", PRM_PY), ("merge", MERGE_PY)):
        open(f"/tmp/{name}.py", "w").write(sub(code))
    log("generating")
    sh("python /tmp/gen.py")
    log("judging")
    subprocess.run("python /tmp/judge.py", shell=True)       # a checker failing must not lose the rest
    log("prm")
    subprocess.run("python /tmp/prm.py", shell=True)
    sh("python /tmp/merge.py")
    log("done")
