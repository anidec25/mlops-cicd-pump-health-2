import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

import joblib
import numpy as np
from sklearn.metrics import roc_auc_score

import pumps
import train

AUC_FLOOR = 0.84
RECALL_FLOOR = 0.25
MAX_AUC_DROP = 0.01


def load(model_dir):
    return (
        joblib.load(model_dir / "model.joblib"),
        json.loads(
            (model_dir / "meta.json").read_text()
        )
    )


def load_from_main():
    d = Path(tempfile.mkdtemp())

    for name in ("model.joblib", "meta.json"):
        blob = subprocess.run(
            ["git", "show", f"origin/main:model/{name}"],
            capture_output=True,
            check=True
        ).stdout

        (d / name).write_bytes(blob)

    return load(d)


def score(model, meta, X, y):
    p = model.predict_proba(X)[:, 1]

    flagged = p >= meta["threshold"]

    return {
        "auc": roc_auc_score(y, p),
        "recall": flagged[y == 1].mean(),
        "flagged": flagged.mean()
    }


def main():
    new, new_meta = load(Path("model"))
    old, old_meta = load_from_main()

    X, y, _ = pumps.split(
        pumps.read_csv("data/holdout.csv")
    )

    a = score(old, old_meta, X, y)
    b = score(new, new_meta, X, y)

    lines = [
        "| holdout, 5,000 readings | main | this change |",
        "|---|---|---|",
        f"| ROC AUC | {a['auc']:.3f} | {b['auc']:.3f} |",
        f"| threshold | {old_meta['threshold']} | {new_meta['threshold']} |",
        f"| recall at the threshold | {a['recall']:.3f} | {b['recall']:.3f} |",
        f"| pumps flagged | {a['flagged']:.1%} | {b['flagged']:.1%} |"
    ]

    weeks = new_meta.get("trained_on_weeks")

    if weeks:
        _, Xr, _, yr, _, sr = train.recent_split(*weeks)

        lines += [
            "",
            f"| weeks {weeks[0]} to {weeks[1]}, 30% held back | main | this change |",
            "|---|---|---|"
        ]

        for s in sorted(set(sr)):
            k = sr == s

            lines.append(
                f"| {s} recall | {score(old, old_meta, Xr[k], yr[k])['recall']:.3f} "
                f"| {score(new, new_meta, Xr[k], yr[k])['recall']:.3f} |"
            )

    checks = [
        (
            b["auc"] >= AUC_FLOOR,
            f"ROC AUC {b['auc']:.3f}, floor {AUC_FLOOR}"
        ),
        (
            b["recall"] >= RECALL_FLOOR,
            f"recall {b['recall']:.3f}, floor {RECALL_FLOOR}"
        ),
        (
            a["auc"] - b["auc"] <= MAX_AUC_DROP,
            f"ROC AUC {b['auc'] - a['auc']:+.3f} against main's, may not drop more than {MAX_AUC_DROP}"
        )
    ]

    lines += [""] + [
        f"- {'PASS' if ok else 'FAIL'} {text}"
        for ok, text in checks
    ]

    report = "\n".join(lines)

    print(report)

    if os.environ.get("GITHUB_STEP_SUMMARY"):
        with open(os.environ["GITHUB_STEP_SUMMARY"], "a") as f:
            f.write("## Model-quality gate\n\n" + report + "\n")

    if not all(ok for ok, _ in checks):
        sys.exit(1)


if __name__ == "__main__":
    main()