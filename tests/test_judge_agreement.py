import csv

from evals import judge_agreement


def test_export_then_score_offline(tmp_path):
    out = tmp_path / "to_label.csv"
    judge_agreement.export(out, offline=True, limit=4)
    rows = list(csv.DictReader(out.open()))
    assert len(rows) == 4 and all(r["headline"] for r in rows)

    # Fake "human" labels: agree with the scripted critic on half the rows.
    for i, r in enumerate(rows):
        for d in judge_agreement.DIMENSIONS:
            r[f"human_{d}"] = "4" if i % 2 == 0 else "2"
        r["human_verdict"] = "pass" if i % 2 == 0 else "revise"
    labels = tmp_path / "labels.csv"
    with labels.open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=judge_agreement.FIELDS)
        w.writeheader()
        w.writerows(rows)

    report = judge_agreement.score(labels, offline=True)
    assert report["n"] == 4
    assert report["verdict_agreement"] == 0.5
    # The scripted pairwise judge always says "A": the probe must flag it.
    assert report["position_consistency"] == 0.0
