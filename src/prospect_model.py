"""Value-over-slot model: do measurables + position predict career value beyond draft slot?

Target: av_norm minus the isotonic average for that draft slot (so it only learns what
the slot does not already explain). Trained on classes <= MODEL_TRAIN_END, so it never
sees the backtest classes. Validation is out-of-sample on 2015-2018 (trained on 2003-2014).
The honest result is reported in results/value_model_validation.json.
"""
import json

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.isotonic import IsotonicRegression

from .config import MODEL_TRAIN_END, MODEL_TRAIN_START, RES, SEED
from .data_prep import POS_CATS, load_draft_table

NUM = ["age", "ht", "wt", "forty", "vertical", "broad_jump", "cone", "shuttle", "bench"]


def make_X(df: pd.DataFrame) -> pd.DataFrame:
    """Accepts a draft-table slice (cols: age, ht_in, wt, ...) and a pos_cat column."""
    X = pd.DataFrame({
        "age": pd.to_numeric(df["age"], errors="coerce"),
        "ht": pd.to_numeric(df["ht_in"], errors="coerce"),
        "wt": pd.to_numeric(df["wt"], errors="coerce"),
        "forty": pd.to_numeric(df["forty"], errors="coerce"),
        "vertical": pd.to_numeric(df["vertical"], errors="coerce"),
        "broad_jump": pd.to_numeric(df["broad_jump"], errors="coerce"),
        "cone": pd.to_numeric(df["cone"], errors="coerce"),
        "shuttle": pd.to_numeric(df["shuttle"], errors="coerce"),
        "bench": pd.to_numeric(df["bench"], errors="coerce"),
    }).reset_index(drop=True)
    pos = df["pos_cat"].reset_index(drop=True)
    for p in POS_CATS:
        X[f"pos_{p}"] = (pos == p).astype(float)
    return X


class ProspectModel:
    def __init__(self, iso, gbm, pred_std):
        self.iso, self.gbm, self.pred_std = iso, gbm, pred_std

    def predict(self, df: pd.DataFrame) -> np.ndarray:
        return self.gbm.predict(make_X(df))


def _new_gbm():
    return HistGradientBoostingRegressor(max_depth=3, learning_rate=0.05, max_iter=150,
                                         min_samples_leaf=40, l2_regularization=1.0,
                                         random_state=SEED)


def fit(train_start=MODEL_TRAIN_START, train_end=MODEL_TRAIN_END) -> ProspectModel:
    d = load_draft_table()
    d = d[(d["season"] >= train_start) & (d["season"] <= train_end)]
    iso = IsotonicRegression(increasing=False, out_of_bounds="clip").fit(d["pick"], d["av_norm"])
    resid = d["av_norm"] - iso.predict(d["pick"])
    gbm = _new_gbm().fit(make_X(d), resid)
    return ProspectModel(iso, gbm, float(np.std(gbm.predict(make_X(d)))))


def validate() -> dict:
    """Train on 2003-2014, test on 2015-2018; compare to predicting zero residual."""
    d = load_draft_table()
    tr = d[(d["season"] >= MODEL_TRAIN_START) & (d["season"] <= 2014)]
    te = d[(d["season"] >= 2015) & (d["season"] <= 2018)]
    iso = IsotonicRegression(increasing=False, out_of_bounds="clip").fit(tr["pick"], tr["av_norm"])
    gbm = _new_gbm().fit(make_X(tr), tr["av_norm"] - iso.predict(tr["pick"]))
    y = (te["av_norm"] - iso.predict(te["pick"])).values
    p = gbm.predict(make_X(te))
    def r2(y, p):
        return float(1 - ((y - p) ** 2).sum() / (y ** 2).sum())
    out = {
        "train": "2003-2014", "test": "2015-2018", "n_test": int(len(te)),
        "r2_vs_zero_residual_all": r2(y, p),
        "corr_all": float(np.corrcoef(y, p)[0, 1]),
    }
    m = te["pick"].values <= 100
    out["n_test_top100"] = int(m.sum())
    out["r2_vs_zero_residual_top100"] = r2(y[m], p[m])
    out["corr_top100"] = float(np.corrcoef(y[m], p[m])[0, 1])
    (RES / "value_model_validation.json").write_text(json.dumps(out, indent=2))
    return out


if __name__ == "__main__":
    print(json.dumps(validate(), indent=2))
