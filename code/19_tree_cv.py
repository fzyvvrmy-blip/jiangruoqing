"""Week 6 C07. Tune on earlier months, then freeze settings for the HHI comparison."""
import argparse
import pandas as pd
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from ml_common import load, split, design, evaluate, OUT
from sklearn.metrics import roc_auc_score

STAGES = [25, 50, 75, 100, 125]
DEPTHS = [12, 20]
SAMPLE = 120_000


def classifier(method, value, seed=42):
    if method == "rf":
        return RandomForestClassifier(n_estimators=128, max_features="sqrt",
            max_depth=value, min_samples_leaf=20, bootstrap=True,
            random_state=seed, n_jobs=4)
    return GradientBoostingClassifier(n_estimators=value, learning_rate=0.05,
        max_depth=2, min_samples_leaf=20, subsample=1.0, random_state=seed)


def tune(df, method):
    # Only the baseline is tuned. The two feature sets then use identical settings.
    rows = []
    for month in [4, 5]:
        train, valid = split(df, month)
        sample = train.sample(n=SAMPLE, random_state=42)
        X, V, _ = design(sample, valid)
        X, V = X[:, :-1], V[:, :-1]  # omit HHI
        if method == "rf":
            for depth in DEPTHS:
                model = classifier(method, depth).fit(X, sample.y)
                auc = roc_auc_score(valid.y, model.predict_proba(V)[:, 1])
                rows.append(dict(month=month, value=depth, auc=auc))
        else:
            model = classifier(method, max(STAGES)).fit(X, sample.y)
            for stage, p in enumerate(model.staged_predict_proba(V), 1):
                if stage in STAGES:
                    rows.append(dict(month=month, value=stage, auc=roc_auc_score(valid.y, p[:, 1])))
        print(method, rows[-1], flush=True)
    scores = pd.DataFrame(rows)
    scores["mean_auc"] = scores.groupby("value").auc.transform("mean")
    best = int(scores.groupby("value").auc.mean().idxmax())
    scores["selected"] = scores.value == best
    scores.to_csv(OUT / f"{method}_tuning.csv", index=False)
    return best


def run(method, repeat):
    df = load()
    assert len(df) == 6174948
    seed = 2024 if repeat else 42
    if repeat:
        scores = pd.read_csv(OUT / f"{method}_tuning.csv")
        best = int(scores.loc[scores.selected, "value"].iloc[0])
    else:
        best = tune(df, method)
    print(method, "selected", best, flush=True)
    rows = []
    for month in range(6, 11):
        train, valid = split(df, month)
        sample = train.sample(n=SAMPLE, random_state=seed)
        X, V, _ = design(sample, valid)
        predictions = {}
        for key, columns in [("no_hhi", slice(None, -1)), ("with_hhi", slice(None))]:
            model = classifier(method, best, seed).fit(X[:, columns], sample.y)
            predictions[key] = model.predict_proba(V[:, columns])[:, 1]
        row = evaluate(month, len(train), valid, predictions)
        row.update(fit_n=len(sample), selected=best)
        rows.append(row)
    suffix = "_repeat" if repeat else ""
    pd.DataFrame(rows).to_csv(OUT / f"{method}{suffix}.csv", index=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("method", choices=["rf", "gbdt"])
    parser.add_argument("--repeat", action="store_true", help="Repeat with a new sample and seed, without retuning")
    args = parser.parse_args()
    run(args.method, args.repeat)
