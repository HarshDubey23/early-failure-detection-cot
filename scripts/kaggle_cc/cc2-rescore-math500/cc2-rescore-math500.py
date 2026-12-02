"""Kaggle (2x T4), amendment 5 runs G2-G4. One template; the CFG line is the only difference between kernels.
  mode "rescore_gen": score the generations.jsonl of an earlier generate kernel (kernel source; round 4).
  mode "rescore": score existing MATH-500 samples (private dataset cc-rescore-samples) with new checkers (G2).
  mode "generate": N solutions per problem of DATA with GEN (vLLM, temperature 0.7, top_p 0.95), graded with
  math-verify, token counts and token log-prob summaries saved (G3, G4); then the checkers score every solution.
Checkers (each P(correct), weakest step):
  qprm  Qwen/Qwen2.5-Math-PRM-7B   (softmax at <extra_0> step separators, steps split on blank lines)
  sky   Skywork/Skywork-o1-Open-PRM-Qwen-2.5-1.5B  (sigmoid value head at "\n" step tokens, official repo code)
Output /kaggle/working/exp/samples.jsonl: problem_id, k, answer, correct, <checker>, <checker>_tokens,
prompt_tokens, completion_tokens, lp_sum, lp_mean, lp_min, lp_tail (mean of last 32 token log-probs).
"""
import json
import os
import subprocess
import time

CFG = {"mode": "rescore", "data": "math500", "gen": None, "n": 8, "max_tokens": 0, "max_len": 0, "checkers": ["sky"], "inputs": ["qwen15_math500", "phi35_math500"]}
OUT = "/kaggle/working/exp"
START = time.time()
BUDGET_H = 10.5          # stop starting new checkers after this many hours (Kaggle kills at 12 h, losing outputs)
os.makedirs(OUT, exist_ok=True)


def sh(cmd, must=True):
    print("$", cmd, flush=True)
    rc = subprocess.run(cmd, shell=True).returncode
    if rc and must:
        raise SystemExit("failed: " + cmd)
    return rc


def log(msg):
    with open(f"{OUT}/run.log", "a") as fh:
        fh.write(f"[+{(time.time() - START) / 60:.1f} min] {msg}\n")
    print(msg, flush=True)


PROBLEMS_PY = r'''
import json
from datasets import load_dataset
CFG = json.loads(open("/tmp/cfg.json").read())
if CFG["data"] == "olympiad":
    import pandas as pd
    from huggingface_hub import hf_hub_download
    p = hf_hub_download("Hothan/OlympiadBench", "OlympiadBench/OE_TO_maths_en_COMP/OE_TO_maths_en_COMP.parquet", repo_type="dataset")
    d = pd.read_parquet(p)
    items = [{"id": f"olympiad/{r.id}", "problem": r.question, "gold": ", ".join(str(a).strip("$ ") for a in list(r.final_answer))}
             for r in d.itertuples()]
else:
    ds = load_dataset("HuggingFaceH4/MATH-500", split="test")
    items = [{"id": r["unique_id"], "problem": r["problem"], "gold": r["answer"]} for r in ds]
json.dump(items, open("/kaggle/working/exp/problems.json", "w"))
'''

GEN_PY = r'''
import json, numpy as np
from math_verify import parse, verify
from vllm import LLM, SamplingParams
CFG = json.loads(open("/tmp/cfg.json").read())
items = json.load(open("/kaggle/working/exp/problems.json"))
tp = 2 if "7B" in CFG["gen"] else 1
llm = LLM(CFG["gen"], dtype="half", gpu_memory_utilization=0.85, max_model_len=CFG["max_len"], seed=0, tensor_parallel_size=tp)
tok = llm.get_tokenizer()
P = [tok.apply_chat_template([{"role": "user", "content": it["problem"] + "\nPlease reason step by step, and put your final answer within \\boxed{}."}], tokenize=False, add_generation_prompt=True) for it in items]
outs = llm.generate(P, SamplingParams(n=CFG["n"], temperature=0.7, top_p=0.95, max_tokens=CFG["max_tokens"], seed=0, logprobs=0))
lps = []
with open("/kaggle/working/exp/generations.jsonl", "w") as f:
    for it, o in zip(items, outs):
        gold = parse("$" + it["gold"] + "$")
        for k, c in enumerate(o.outputs):
            lp = np.array([next(iter(d.values())).logprob if d else 0.0 for d in (c.logprobs or [])], dtype=np.float32)
            lps.append(lp.astype(np.float16))
            pred = parse(c.text)
            f.write(json.dumps({"problem_id": it["id"], "problem": it["problem"], "k": k, "text": c.text,
                                "answer": str(pred[-1]) if pred else None,
                                "correct": bool(pred) and bool(verify(gold, pred)), "finish": c.finish_reason,
                                "prompt_tokens": len(o.prompt_token_ids), "completion_tokens": len(c.token_ids),
                                "lp_sum": float(lp.sum()), "lp_mean": float(lp.mean()) if len(lp) else 0.0,
                                "lp_min": float(lp.min()) if len(lp) else 0.0,
                                "lp_tail": float(lp[-32:].mean()) if len(lp) else 0.0}) + "\n")
off = np.cumsum([0] + [len(x) for x in lps])
np.savez_compressed("/kaggle/working/exp/token_logprobs.npz", lp=np.concatenate(lps), offsets=off)
'''

RESCORE_GEN_PY = r'''
import glob, shutil
paths = sorted(glob.glob("/kaggle/input/**/generations.jsonl", recursive=True))   # another kernel's generations
assert len(paths) == 1, paths
shutil.copy(paths[0], "/kaggle/working/exp/generations.jsonl")
'''

RESCORE_PY = r'''
import glob, json
items = {it["id"]: it["problem"] for it in json.load(open("/kaggle/working/exp/problems.json"))}
with open("/kaggle/working/exp/generations.jsonl", "w") as f:
    paths = sorted(glob.glob("/kaggle/input/**/*.jsonl", recursive=True))   # mount path differs across Kaggle images
    assert paths, "no input samples under /kaggle/input"
    for path in paths:
        run = path.split("/")[-1].replace(".jsonl", "")
        for l in open(path):
            r = json.loads(l)
            f.write(json.dumps({"problem_id": f"{run}|{r['problem_id']}", "problem": items[r["problem_id"]], "k": r["k"],
                                "text": r["text"], "answer": r["answer"], "correct": r["correct"]}) + "\n")
'''

QPRM_PY = r'''
import json, re, torch, torch.nn.functional as F
from transformers import AutoConfig, AutoModel, AutoTokenizer
M = "Qwen/Qwen2.5-Math-PRM-7B"
tok = AutoTokenizer.from_pretrained(M, trust_remote_code=True)
cfg = AutoConfig.from_pretrained(M, trust_remote_code=True)
if getattr(cfg, "pad_token_id", None) is None:      # newer transformers drop the default; the remote code reads it
    cfg.pad_token_id = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
model = AutoModel.from_pretrained(M, config=cfg, device_map="auto", torch_dtype=torch.float16, trust_remote_code=True).eval()
dev = next(model.parameters()).device
sep = tok.encode("<extra_0>")[0]
rows = [json.loads(l) for l in open("/kaggle/working/exp/generations.jsonl")]
def steps(t):
    s = [p.strip() for p in re.split(r"\n\s*\n", t) if p.strip()]
    return s[:40] or [t.strip() or "(empty)"]
with open("/kaggle/working/exp/qprm.jsonl", "w") as f:
    for r in rows:
        msgs = [{"role": "system", "content": "Please reason step by step, and put your final answer within \\boxed{}."},
                {"role": "user", "content": r["problem"]},
                {"role": "assistant", "content": "<extra_0>".join(steps(r["text"])) + "<extra_0>"}]
        ids = tok.encode(tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=False), return_tensors="pt")[:, :4000].to(dev)
        with torch.no_grad():
            p = F.softmax(model(input_ids=ids)[0].float(), dim=-1)[0, :, 1][ids[0] == sep].tolist()
        f.write(json.dumps({"problem_id": r["problem_id"], "k": r["k"], "qprm": min(p) if p else 0.0, "qprm_tokens": int(ids.shape[1])}) + "\n")
'''

SKY_PY = r'''
import json, sys, torch
sys.path.insert(0, "/tmp/skywork-o1-prm-inference")
from transformers import AutoTokenizer
from model_utils.prm_model import PRM_MODEL
from model_utils.io_utils import prepare_input, derive_step_rewards
M = "Skywork/Skywork-o1-Open-PRM-Qwen-2.5-1.5B"
tok = AutoTokenizer.from_pretrained(M, trust_remote_code=True)
model = PRM_MODEL.from_pretrained(M, torch_dtype=torch.float16).cuda().eval()
# round 6: PRM_MODEL.forward also builds lm_logits.float() over the 151k vocabulary (CUDA OOM on T4 in round 5);
# only the value head is needed, so run the base transformer and the head directly, one sample at a time
base, head = model.pretrained_model.model, model.v_head
rows = [json.loads(l) for l in open("/kaggle/working/exp/generations.jsonl")]
with open("/kaggle/working/exp/sky.jsonl", "w") as f:
    for r in rows:
        ids, _, flags = prepare_input(r["problem"], r["text"], tokenizer=tok, step_token="\n")
        ids, flags = ids[:4000], flags[:4000]
        with torch.no_grad():
            h = base(input_ids=torch.tensor([ids]).cuda()).last_hidden_state
            rw = torch.sigmoid(head(h).squeeze(-1).float()).cpu()
        s = derive_step_rewards(rw, torch.tensor([flags]))[0]
        f.write(json.dumps({"problem_id": r["problem_id"], "k": r["k"], "sky": min(s) if s else 0.0, "sky_tokens": len(ids)}) + "\n")
'''

MERGE_PY = r'''
import json
CFG = json.loads(open("/tmp/cfg.json").read())
g = [json.loads(l) for l in open("/kaggle/working/exp/generations.jsonl")]
def load(name):
    try:
        return {(r["problem_id"], r["k"]): r for r in map(json.loads, open(f"/kaggle/working/exp/{name}.jsonl"))}
    except FileNotFoundError:
        return {}
sc = {c: load(c) for c in CFG["checkers"]}
with open("/kaggle/working/exp/samples.jsonl", "w") as f:
    for r in g:
        key = (r["problem_id"], r["k"])
        row = {k: v for k, v in r.items() if k not in ("problem",)}
        row["text"] = r["text"][:4000]
        for c in CFG["checkers"]:
            row[c] = sc[c].get(key, {}).get(c)
            row[c + "_tokens"] = sc[c].get(key, {}).get(c + "_tokens")
        f.write(json.dumps(row) + "\n")
'''

if __name__ == "__main__":
    open("/tmp/cfg.json", "w").write(json.dumps(CFG))
    log(f"config {CFG}")
    if CFG["mode"] == "generate":
        sh("pip install -q vllm 'math-verify[antlr4_13_2]' 2>&1 | tail -n 3")
        sh("pip uninstall -y -q torchaudio || true")
    if "sky" in CFG["checkers"]:
        sh("git clone -q https://github.com/SkyworkAI/skywork-o1-prm-inference.git /tmp/skywork-o1-prm-inference", must=False)
    for name, code in (("problems", PROBLEMS_PY), ("gen", GEN_PY), ("rescore", RESCORE_PY), ("rescore_gen", RESCORE_GEN_PY), ("qprm", QPRM_PY),
                       ("sky", SKY_PY), ("merge", MERGE_PY)):
        open(f"/tmp/{name}.py", "w").write(code)
    sh("python /tmp/problems.py")
    log("generating" if CFG["mode"] == "generate" else "collecting samples")
    sh({"generate": "python /tmp/gen.py", "rescore": "python /tmp/rescore.py", "rescore_gen": "python /tmp/rescore_gen.py"}[CFG["mode"]])
    # round 4: the image's transformers broke both checkers (no pad_token_id default, no PRM_MODEL.device); pin a 4.x
    sh("pip install -q 'transformers>=4.45,<4.50' 2>&1 | tail -n 3", must=False)
    for c in CFG["checkers"]:                       # a checker failing must not lose the rest
        if (time.time() - START) / 3600 > BUDGET_H:
            log(f"skipping {c}: time budget")
            continue
        log(f"checker {c}")
        rc = sh(f"python /tmp/{c}.py", must=False)
        log(f"checker {c} rc={rc}")
    sh("python /tmp/merge.py")
    log("done")
