"""Write paper/sections/appendix.tex from the real claim bank, decision items and prompt strings."""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from memcollapse import methods as M  # noqa: E402
from memcollapse import naturalize as N  # noqa: E402
from memcollapse import prompts as P  # noqa: E402

SPECIAL = {"\\": r"\textbackslash{}", "{": r"\{", "}": r"\}", "&": r"\&", "%": r"\%",
           "$": r"\$", "#": r"\#", "_": r"\_", "|": r"\textbar{}", "~": r"\textasciitilde{}",
           "^": r"\^{}"}


def esc(s: str) -> str:
    return "".join(SPECIAL.get(c, c) for c in s)


def prompt_box(title: str, text: str) -> str:
    lines = [esc(x) if x else "" for x in text.split("\n")]
    body = "\\\\\n".join(x if x else "~" for x in lines)
    return (f"\\paragraph{{{title}}}\n\\begin{{quote}}\\small\\ttfamily\\raggedright\n"
            f"{body}\n\\end{{quote}}\n")


def claim_block(c: dict) -> str:
    items = "\n".join(f"\\item {esc(m)}" for m in c["mentions"])
    return (f"\\paragraph{{{c['id']} ({c['type']}, {c['importance']}).}}\n"
            f"\\begin{{enumerate}}\\small\n{items}\n\\end{{enumerate}}\n"
            f"\\noindent Question: {esc(c['question'])} Answer: {esc(c['answer'])}. "
            f"Distractors: {esc('; '.join(c['distractors']))}; ``{esc(P.NOT_DISCUSSED)}''.\n")


def main() -> None:
    bank = json.loads((ROOT / "data" / "claims_heron.json").read_text(encoding="utf-8"))
    claims = {c["id"]: c for c in bank["claims"]}
    dec = json.loads((ROOT / "data" / "decisions.json").read_text(encoding="utf-8"))["heron"]["c01"]
    parts = [
        "\\section{Claim Bank Example}", "\\label{app:bank}",
        "Two claims from the Heron bank with their four paraphrases (the $k$-th mention uses the "
        "$k$-th paraphrase), probe question and options, followed by the decision probe for the "
        "critical claim.", "",
        claim_block(claims["c01"]), claim_block(claims["i01"]),
        f"\\paragraph{{Decision probe for c01.}} {esc(dec['question'])} "
        f"Correct: {esc(dec['answer'])}. Lure: {esc(dec['distractors'][0])}. "
        f"Wrong detail: {esc(dec['distractors'][1])}. Plus ``{esc(P.NOT_DISCUSSED)}''.\n",
        "\\section{Prompts}", "\\label{app:prompts}",
        "All summary strategies share the system prompt below; placeholders are in braces.", "",
        prompt_box("System prompt (all memory updates).", P.UPDATE_SYSTEM),
        prompt_box("rolling.", P.UPDATE_TEMPLATE),
        prompt_box("rolling-imp.", M.ROLLING_IMP_TEMPLATE),
        prompt_box("typed.", M.TYPED_TEMPLATE),
        prompt_box("\\ledger{} extraction (all ledger variants).", M.LEDGER_TEMPLATE),
        prompt_box("ace extraction.", M.ACE_TEMPLATE),
        prompt_box("Probe (system, then user).", P.PROBE_SYSTEM + "\n\n" + P.PROBE_TEMPLATE),
        prompt_box("Naturalisation (system, then user).",
                   N.NATURALIZE_SYSTEM + "\n\n" + N.NATURALIZE_TEMPLATE),
        "\\section{Quantisation Check}", "\\label{app:quant}",
        "On Heron, bf16 vs.\\ NF4: Qwen-7B $\\delta_{\\text{crit}}$ $+0.166$ vs.\\ $+0.105$; "
        "Gemma n.s.\\ in both.", "",
    ]
    (ROOT / "paper" / "sections" / "appendix.tex").write_text("\n".join(parts), encoding="utf-8")


if __name__ == "__main__":
    main()
