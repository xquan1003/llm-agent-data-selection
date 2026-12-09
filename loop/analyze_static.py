"""How much of the model's ranking errors do the static columns explain?

    python loop/analyze_static.py runs/X/eval/diag.parquet [--out runs/X/eval/static_analysis]

If columns that are known without the model (move kind, candidate counts, how often the cited lemma occurs in
training, origin of the theorem, ...) explain little of where the model ranks the human move, an agent that
selects training data by those columns has nothing to work with. This fits gradient-boosted trees on the
discover half and scores them on the confirm half (the halves share no theorem group), for nested column sets:

  kind      the move kind alone
  size      + the number of legal moves of each kind, goal width, variables
  decision  + every other per-decision column
  theorem   + the theorem's columns (origin, session, proof size, ...)

Targets: log(1 + rank) and nll (R^2 on the confirm half), and whether the human move is in the top 10 (AUC).
It also prints, per move kind, a depth-3 tree on the full column set: the slices a script finds without an LLM.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
from sklearn.inspection import permutation_importance
from sklearn.metrics import r2_score, roc_auc_score
from sklearn.tree import DecisionTreeRegressor, export_text

import agent_tools as T
import db

SIZE = ["n_inst", "n_split", "n_cite", "goal_width", "nv", "n_exists"]
DECISION = ["step", "step_frac", "children", "changes_goal", "k_from_end", "v_is_fresh", "inst_closes",
            "inst_closes_w", "inst_feat_rank", "lemma_synthetic", "lemma_is_def", "lemma_cites_part",
            "lemma_cites_all", "cite_overlap", "cite_overlap_rank"]
THEOREM = ["origin", "session", "part_depth", "claim_decisions", "claim_tree_depth", "style", "stmt_len"]
CATEGORICAL = ["kind", "origin", "session", "style"]
SETS = {"kind": ["kind"], "size": ["kind"] + SIZE, "decision": ["kind"] + SIZE + DECISION,
        "theorem": ["kind"] + SIZE + DECISION + THEOREM}


def load(parquet: str):
    con = db.connect()
    cols = SETS["theorem"]
    df = db.frame(con, f"select half, rank, nll, {', '.join(cols)} from ({T.diag_view(parquet, None)})")
    for c in CATEGORICAL:
        df[c] = df[c].astype("category").cat.codes.astype(float)  # -1 for missing
    for c in cols:
        df[c] = df[c].astype(float)
    return df


def fit_scores(df, cols: list[str]) -> dict:
    full = cols == SETS["theorem"]
    cols = [c for c in cols if df[c].notna().any() and df[c].nunique() > 1] or cols[:1]
    df = df.fillna(-1)
    tr, te = df[df.half == 0], df[df.half == 1]
    out = {"n_train": len(tr), "n_test": len(te)}
    for name, y in (("log_rank", lambda d: np.log1p(d["rank"])), ("nll", lambda d: d["nll"])):
        m = HistGradientBoostingRegressor(max_iter=200, learning_rate=0.08, random_state=0).fit(tr[cols], y(tr))
        out[f"r2_{name}"] = float(r2_score(y(te), m.predict(te[cols])))
    y = lambda d: (d["rank"] < 10).astype(int)
    if 0 < y(tr).mean() < 1 and 0 < y(te).mean() < 1:
        m = HistGradientBoostingClassifier(max_iter=200, learning_rate=0.08, random_state=0).fit(tr[cols], y(tr))
        out["auc_top10"] = float(roc_auc_score(y(te), m.predict_proba(te[cols])[:, 1]))
        if full:
            imp = permutation_importance(m, te[cols], y(te), n_repeats=5, random_state=0, scoring="roc_auc")
            order = np.argsort(-imp.importances_mean)[:8]
            out["top_columns"] = [(cols[i], round(float(imp.importances_mean[i]), 4)) for i in order]
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("parquet")
    ap.add_argument("--out", default="")
    a = ap.parse_args()
    df = load(a.parquet)
    kinds = db.rows(db.connect(), f"select distinct kind from '{a.parquet}' order by 1")
    kind_code = {k[0]: float(i) for i, k in enumerate(kinds)}  # categories are coded in sorted order
    report: dict = {"all": {}, "by_kind": {}, "trees": {}}
    lines = []
    for name, cols in SETS.items():
        report["all"][name] = fit_scores(df, cols)
    lines.append("All decisions (confirm half): column set, R2 of log(1+rank), R2 of nll, AUC of top-10")
    for name, r in report["all"].items():
        lines.append(f"  {name:9s} {r['r2_log_rank']:6.3f} {r['r2_nll']:6.3f} {r.get('auc_top10', float('nan')):6.3f}")
    lines.append(f"  most useful columns for top-10 (drop in AUC when shuffled): {report['all']['theorem'].get('top_columns')}")
    for kind, code in kind_code.items():
        sub = df[df.kind == code]
        if len(sub) < 400:
            continue
        report["by_kind"][kind] = {name: fit_scores(sub, cols) for name, cols in SETS.items() if name != "kind"}
        lines.append(f"\n{kind}: {len(sub)} decisions; top-10 rate {float((sub['rank'] < 10).mean()):.3f}, "
                     f"median rank {float(sub['rank'].median()):.0f}")
        for name, r in report["by_kind"][kind].items():
            lines.append(f"  {name:9s} {r['r2_log_rank']:6.3f} {r['r2_nll']:6.3f} {r.get('auc_top10', float('nan')):6.3f}")
        lines.append(f"  most useful columns: {report['by_kind'][kind]['theorem'].get('top_columns')}")
        cols = [c for c in SETS["theorem"] if c != "kind"]
        tr = sub[sub.half == 0]
        tree = DecisionTreeRegressor(max_depth=3, min_samples_leaf=max(50, len(tr) // 40), random_state=0)
        tree.fit(tr[cols].fillna(-1), (tr["rank"] < 10).astype(float))
        text = export_text(tree, feature_names=cols, decimals=2)
        report["trees"][kind] = text
        lines.append("  depth-3 tree on the discover half (value = top-10 rate):")
        lines += ["    " + x for x in text.splitlines()]
    text = "\n".join(lines)
    print(text)
    if a.out:
        Path(a.out + ".txt").write_text(text, encoding="utf-8")
        Path(a.out + ".json").write_text(json.dumps(report, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
