"""Deterministic check of the calculations an answer writes out ("14 - 4 + 2 = 12").

For every '=' in a sentence, the arithmetic on its left is evaluated exactly and compared with the number on its
right. Operands must be numbers stated in the document (digits or number words) or results of earlier equations in
the same answer. A sentence is 'ok' when it has at least one equation, all are correct and all operands are grounded.
This checks arithmetic only: it cannot tell whether the answer used the right calculation, and it says nothing about
calculations that are not written out. It is a rule, not a model, and it gives no confidence value.
"""
from __future__ import annotations

import ast
import operator
import re

WORDS = {w: i for i, w in enumerate("zero one two three four five six seven eight nine ten eleven twelve thirteen "
                                    "fourteen fifteen sixteen seventeen eighteen nineteen twenty".split())}
WORDS.update(thirty=30, forty=40, fifty=50, sixty=60, seventy=70, eighty=80, ninety=90, hundred=100, thousand=1000,
             twice=2, double=2, half=2, triple=3)
NUM = r"\d[\d,]*(?:\.\d+)?"
OPS = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul, ast.Div: operator.truediv}


def numbers(text: str) -> set[float]:
    found = {float(m.replace(",", "")) for m in re.findall(NUM, text)}
    return found | {float(v) for w, v in WORDS.items() if re.search(rf"\b{w}\b", text, re.I)}


def _eval(node):
    if isinstance(node, ast.Expression):
        return _eval(node.body)
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
        return float(node.value)
    if isinstance(node, ast.BinOp) and type(node.op) in OPS:
        return OPS[type(node.op)](_eval(node.left), _eval(node.right))
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub):
        return -_eval(node.operand)
    raise ValueError("not arithmetic")


def _lhs(text: str) -> str:
    """The longest arithmetic expression that ends where text ends."""
    m = re.search(r"[\d\s.+\-*/()]*$", text)
    expr = m.group(0).strip() if m else ""
    while expr.count("(") > expr.count(")"):          # drop an unmatched opening bracket on the left
        expr = expr[expr.index("(") + 1:].strip()
    return expr.lstrip("+*/) ").strip()


def equations(sentence: str) -> list[dict]:
    s = re.sub(r"\(\s*[A-Za-z][^()]*\)", " ", sentence)                   # labels: "14 (initial)"
    s = s.replace("−", "-").replace("–", "-").replace("÷", "/").replace("×", "*")
    s = re.sub(r"(?<=[\d)])\s*[xX]\s*(?=[\d(])", " * ", s)
    s = re.sub(r"(?<=\d),(?=\d{3}\b)", "", s)
    out = []
    for m in re.finditer(r"=\s*(-?" + NUM + ")", s):
        expr = _lhs(s[:m.start()])
        if not re.search(r"[+\-*/]", expr.lstrip("-")):
            continue                                                      # "x = 5" or a bare number: nothing to check
        try:
            value = _eval(ast.parse(expr, mode="eval"))
        except (SyntaxError, ValueError, ZeroDivisionError):
            continue
        rhs_text = m.group(1).replace(",", "")
        rhs = float(rhs_text)
        decimals = len(rhs_text.split(".")[1]) if "." in rhs_text else 0
        out.append({"expression": " ".join(f"{expr} = {m.group(1)}".split()), "value": round(value, 6), "stated": rhs,
                    "correct": abs(value - rhs) <= 0.5 * 10 ** -decimals + 1e-9,
                    "operands": [float(x) for x in re.findall(r"\d+(?:\.\d+)?", expr)]})
    return out


def check(document: str, answer: str, spans: list[tuple[int, int]]) -> dict:
    """Per-sentence verdicts for the sentences at `spans` of `answer`."""
    known, sents = numbers(document), []
    for a, b in spans:
        eqs = equations(answer[a:b])
        for e in eqs:
            e["grounded"] = all(x in known for x in e["operands"])
            if e["correct"] and e["grounded"]:          # only a checked result may feed later equations
                known.add(e["stated"])
        status = (None if not eqs else "wrong" if not all(e["correct"] for e in eqs)
                  else "ok" if all(e["grounded"] for e in eqs) else "ungrounded")
        sents.append({"start": a, "end": b, "status": status, "equations": eqs})
    return {"sentences": sents, "wrong": [e for s in sents for e in s["equations"] if not e["correct"]]}
