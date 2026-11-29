"""One-shot vs rolling: is the frequency bias present in single-pass compression, or amplified by iteration?

The one-shot condition gives the rolling prompt an empty memory and the whole transcript up to t,
once, at t in {4, 8, 12, 16}. Comparing it with rolling (same prompt, same budget, same checkpoints)
separates compression bias from amplification across rewriting rounds.

Usage: python scripts/analyze_oneshot.py OUT.txt
"""
from __future__ import annotations

import sys
from contextlib import redirect_stdout
from pathlib import Path

import pandas as pd
import statsmodels.formula.api as smf

sys.path.insert(0, str(Path(__file__).resolve().parent))
from analyze_bench import load  # noqa: E402

ROOT = Path(__file__).resolve().parents[1] / "results"
DOMAINS = ("heron", "city", "science", "product")
MODELS = {"Qwen2.5-1.5B-Instruct": "Qwen2.5-1.5B-Instruct", "Qwen2.5-7B-Instruct-nf4": "Qwen2.5-7B-Instruct-nf4"}
CHECKPOINTS = (4, 8, 12, 16)


def base_path(domain: str, model: str) -> Path:
    if domain == "heron" and model == "Qwen2.5-1.5B-Instruct":
        return ROOT / "pilot" / f"probes_{model}.jsonl"
    return ROOT / "bench" / f"probes_{domain}_{model}.jsonl"


def load_model(model: str) -> pd.DataFrame:
    paths = [str(base_path(dm, model)) for dm in DOMAINS]
    paths += [str(ROOT / "oneshot" / f"probes_{dm}_{model}.jsonl") for dm in DOMAINS]
    d = load(paths)
    d = d[d.strategy.isin(["full", "rolling", "oneshot"]) & d.t.isin(CHECKPOINTS)]
    d["model"] = model  # pilot file stores the unquantised name for nothing else; force one label
    return d


def lpm(s: pd.DataFrame, treat: str, ctrl: str):
    s = s.assign(m=(s.strategy == treat).astype(int))
    r = smf.ols("y ~ logf * m + since_last + C(claim)", s).fit(
        cov_type="cluster", cov_kwds={"groups": pd.factorize(s["dlg"])[0]})
    return r.params["logf:m"], r.pvalues["logf:m"], r.params["logf"]


def report(d: pd.DataFrame) -> None:
    acc = d.groupby(["importance", "strategy", "budget", "freq"])["y"].mean().unstack("freq").round(3)
    print(acc.to_string())
    print("\nDiD per doubling of f (LPM, claim FE, dialogue-clustered):")
    for imp, g in d.groupby("importance"):
        full = g[g.strategy == "full"]
        for b in (80, 160):
            rows = {}
            for treat, ctrl in (("oneshot", "full"), ("rolling", "full"), ("rolling", "oneshot")):
                gt = g[(g.strategy == treat) & (g.budget == b)]
                gc = full if ctrl == "full" else g[(g.strategy == ctrl) & (g.budget == b)]
                rows[f"{treat}-{ctrl}"] = lpm(pd.concat([gt, gc]), treat, ctrl)
            print(f"  {imp:10s} B={b:<3d} " + " | ".join(
                f"{k}: {v[0]:+.3f} (p={v[1]:.2g})" for k, v in rows.items()))
    print("\nrolling - oneshot DiD by checkpoint (rounds of rewriting = t):")
    for imp, g in d.groupby("importance"):
        for b in (80, 160):
            vals = []
            for t in CHECKPOINTS:
                s = g[(g.t == t) & (g.budget == b) & g.strategy.isin(["rolling", "oneshot"])]
                if s.logf.nunique() > 1 and len(s) > 50:
                    v = lpm(s, "rolling", "oneshot")
                    vals.append(f"t={t}: {v[0]:+.3f} (p={v[1]:.2g}, n={len(s)})")
            print(f"  {imp:10s} B={b:<3d} " + "; ".join(vals))
    print("\nmean accuracy by checkpoint (f pooled):")
    print(d[d.strategy != "full"].groupby(["importance", "strategy", "budget", "t"])["y"].mean()
          .unstack("t").round(3).to_string())


def main() -> None:
    out = Path(sys.argv[1])
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8") as fh, redirect_stdout(fh):
        for model in MODELS:
            print(f"\n======== {model} ========")
            report(load_model(model))
    print(out.read_text(encoding="utf-8"))


if __name__ == "__main__":
    main()
