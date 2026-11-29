"""Robustness of the frequency DiD to specification choices (reviewer checks).

Specs (probability scale, rolling vs full at shared checkpoints, critical or incidental claims):
  base     : y ~ logf*mem + since_last + C(claim), clustered by dialogue (paper Eq. 1)
  fe_time  : + C(since_last) + C(t) instead of the linear time term
  fe_dlg   : + C(dlg) dialogue fixed effects (absorbs co-claim load and dialogue difficulty)
  block    : base spec, clustered by Latin-square rotation block (dialogue index // 3)
  load     : base + mean log-frequency of the other claims in the same dialogue

Usage: python scripts/robust_did.py probes_*.jsonl
"""
from __future__ import annotations

import sys
import warnings

import pandas as pd
import statsmodels.formula.api as smf

from analyze_bench import load

SPECS = {
    "base": ("y ~ logf * mem + since_last + C(claim)", "dlg"),
    "fe_time": ("y ~ logf * mem + C(since_last) + C(t) + C(claim)", "dlg"),
    "fe_dlg": ("y ~ logf * mem + since_last + C(claim) + C(dlg)", "dlg"),
    "block": ("y ~ logf * mem + since_last + C(claim)", "block"),
    "load": ("y ~ logf * mem + since_last + other_logf + C(claim)", "dlg"),
}


def add_covariates(d: pd.DataFrame) -> pd.DataFrame:
    idx = d["dialogue_id"].str.rsplit("-", n=1).str[1].astype(int)
    claims = d.drop_duplicates(["dlg", "claim_id"])[["dlg", "claim_id", "logf"]]
    tot = claims.groupby("dlg")["logf"].agg(["sum", "count"])
    d = d.join(tot, on="dlg")
    other = (d["sum"] - d["logf"]) / (d["count"] - 1)
    return d.assign(block=d["domain"] + ":" + (idx // 3).astype(str), other_logf=other)


def main() -> None:
    d = add_covariates(load(sys.argv[1:]))
    full_t = set(d.loc[d.strategy == "full", "t"])
    for (model, imp), g in d.groupby(["model", "importance"]):
        for b in sorted(g.loc[g.strategy == "rolling", "budget"].unique()):
            s = g[(((g.strategy == "rolling") & (g.budget == b)) | (g.strategy == "full"))
                  & g.t.isin(full_t)].assign(mem=lambda x: (x.strategy == "rolling").astype(int))
            cells = []
            for name, (f, grp) in SPECS.items():
                r = smf.ols(f, s).fit(cov_type="cluster",
                                      cov_kwds={"groups": pd.factorize(s[grp])[0]})
                cells.append(f"{name}={r.params['logf:mem']:+.3f}(p={r.pvalues['logf:mem']:.2g})")
            print(f"{model:24s} {imp:10s} B={b:<3d} " + " ".join(cells))


if __name__ == "__main__":
    warnings.filterwarnings("ignore")
    main()
