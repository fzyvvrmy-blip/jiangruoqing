"""M4Q time validation. Week 3 logistic probabilities and Week 4 expanding windows."""
import warnings
import numpy as np
import pandas as pd
from scipy.special import expit
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from threadpoolctl import threadpool_limits
from ml_common import load, split, design, evaluate, OUT, CATS

# Treat non-convergence as an error rather than publishing a partial fit.
warnings.simplefilter("error", ConvergenceWarning)


def run_fold(df, month):
    train, valid = split(df, month)
    X, V, encoder = design(train, valid, dtype=np.float64)

    # Omit the first dummy in each group because the logit includes an intercept.
    widths = [len(levels) for levels in encoder.categories_]
    starts = np.cumsum([0] + widths[:-1])
    keep = np.ones(X.shape[1], dtype=bool)
    keep[starts] = False
    frequencies = np.asarray(X.sum(axis=0)).ravel() / len(train)

    predictions = {}
    for key in ["no_hhi", "with_hhi"]:
        keep[-1] = key == "with_hhi"
        # Unpenalized likelihood. The solver is suited to sparse airport indicators.
        model = LogisticRegression(C=np.inf, solver="newton-cholesky", tol=1e-10, max_iter=30)
        model.fit(X[:, keep], train.y)

        # Match M4Q: unseen levels get the training-weighted average logit effect.
        # For known levels this is just model.predict_proba(...)[:, 1].
        beta = np.zeros(X.shape[1])
        beta[keep] = model.coef_[0]
        score = model.decision_function(V[:, keep])
        for col, levels, start in zip(CATS, encoder.categories_, starts):
            unseen = ~valid[col].isin(levels).to_numpy()
            group = slice(start, start + len(levels))
            score[unseen] += frequencies[group] @ beta[group]
        predictions[key] = expit(score)
        print(month, key, "iterations", model.n_iter_[0], flush=True)
    row = evaluate(month, len(train), valid, predictions)
    row["fit_n"] = len(train)
    return row


if __name__ == "__main__":
    df = load()
    assert len(df) == 6174948
    with threadpool_limits(limits=2):
        results = [run_fold(df, month) for month in range(6, 11)]
    pd.DataFrame(results).to_csv(OUT / "m4q.csv", index=False)
