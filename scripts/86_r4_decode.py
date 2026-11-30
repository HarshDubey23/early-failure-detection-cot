"""Stage 86 (CPU, ~1 min): repair R4's stored texts (amendment 7 disclosure).

vLLM returned deepseek-math-7b-rl's solutions as raw byte-level tokens (space = 'Ġ', newline = 'Ċ'), so R4's answers
were extracted from encoded text and its PRM scored encoded text. This decodes the texts (GPT-2 byte-to-unicode map),
re-extracts the answers and regrades them against MATH-500 gold with math-verify. The PRM scores are copied unchanged
(they need a GPU to redo). Output: data/external/kaggle/cc-math500-dsmath7b/exp/samples_decoded.jsonl (gitignored).
"""
import json
import sys
from pathlib import Path

from math_verify import parse, verify

ROOT = Path(__file__).resolve().parents[1]
EXP = ROOT / "data/external/kaggle/cc-math500-dsmath7b/exp"


def byte_map() -> dict:
    bs = [*range(ord("!"), ord("~") + 1), *range(ord("¡"), ord("¬") + 1), *range(ord("®"), ord("ÿ") + 1)]
    cs, n = bs[:], 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return {chr(c): b for b, c in zip(bs, cs)}


U = byte_map()


def decode(t: str) -> str:
    """Byte-level text -> UTF-8; text with any character outside the map is left as it is (already decoded)."""
    return bytes(U[ch] for ch in t).decode("utf-8", "replace") if all(ch in U for ch in t) else t


def main() -> None:
    gold_path = sys.argv[1] if len(sys.argv) > 1 else "/tmp/claude-0/tok/math500.jsonl"
    gold = {r["unique_id"]: r["answer"] for r in map(json.loads, open(gold_path))}
    prm = {(r["problem_id"], r["k"]): r["prm"] for r in map(json.loads, open(EXP / "prm.jsonl"))}
    flips = n = 0
    with open(EXP / "samples_decoded.jsonl", "w") as f:
        for r in map(json.loads, open(EXP / "generations.jsonl")):
            t = decode(r["text"])
            p = parse(t)
            ok = bool(p) and bool(verify(parse("$" + gold[r["problem_id"]] + "$"), p))
            flips += ok != r["correct"]
            n += 1
            f.write(json.dumps({"problem_id": r["problem_id"], "problem": r["problem"], "k": r["k"],
                                "answer": str(p[-1]) if p else None, "correct": ok, "correct_encoded": r["correct"],
                                "prm": prm.get((r["problem_id"], r["k"])), "text": t}) + "\n")
    assert decode("aĠbĊc") == "a b\nc"
    print(f"{n} samples, {flips} labels changed by decoding")


if __name__ == "__main__":
    main()
