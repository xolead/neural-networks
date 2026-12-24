import numpy as np
import pandas as pd
import lightgbm as lgb
from config import KS_LIST, TARGETS
from data_loader import load_all
from model import build_features, get_feature_cols, predict_day


def mape(y, p):
    y = np.asarray(y, float)
    p = np.asarray(p, float)
    m = np.abs(y) > 1e-6
    return float(np.mean(np.abs((y[m] - p[m]) / y[m])) * 100)


def metrics(y, p):
    y = np.asarray(y, float)
    p = np.asarray(p, float)
    return {
        "MAE": float(np.mean(np.abs(y - p))),
        "RMSE": float(np.sqrt(np.mean((y - p) ** 2))),
        "MAPE_%": mape(y, p),
        "n": int(len(y)),
    }


def main():
    ks_data = load_all(KS_LIST)
    max_dt = max(df.index.max() for df in ks_data.values())
    test_start = (max_dt - pd.Timedelta(days=30)).normalize()

    # как в evaluate.py: обучение только на данных до test_start
    train_data = {ks: df[df.index < test_start] for ks, df in ks_data.items()}
    feats = build_features(train_data)
    fcols = get_feature_cols(feats)

    rows = []
    models = {}

    for ks in KS_LIST:
        if ks not in ks_data:
            continue
        sub = feats[feats["KS"] == ks].sort_values("DateTime").reset_index(drop=True)
        n_val = max(48, int(len(sub) * 0.10))
        tr_all, va_all = sub.iloc[:-n_val], sub.iloc[-n_val:]

        for tgt in TARGETS:
            tr = tr_all.dropna(subset=[tgt])
            va = va_all.dropna(subset=[tgt])

            m = lgb.LGBMRegressor(
                n_estimators=500, learning_rate=0.05, num_leaves=31,
                min_child_samples=20, subsample=0.8, colsample_bytree=0.8,
                random_state=42, verbose=-1,
            )
            try:
                m.fit(tr[fcols], tr[tgt],
                      eval_X=va[fcols], eval_y=va[tgt],
                      callbacks=[lgb.early_stopping(50, verbose=False)])
            except TypeError:
                m.fit(tr[fcols], tr[tgt],
                      eval_set=[(va[fcols], va[tgt])],
                      callbacks=[lgb.early_stopping(50, verbose=False)])

            models[(ks, tgt)] = m

            for split, part in [("train", tr), ("val", va)]:
                pred = m.predict(part[fcols])
                y = part[tgt].values
                r = metrics(y, pred)
                rows.append({"KS": ks, "target": tgt, "split": split, **r})

    # test — через predict_day по дням, как в evaluate.py
    test_rows = []
    for d in pd.date_range(test_start, max_dt.normalize(), freq="D"):
        preds = predict_day(models, ks_data, d, fcols)
        for _, r in preds.iterrows():
            ks, dt = r["KS"], r["DateTime"]
            if dt not in ks_data[ks].index:
                continue
            for tgt in TARGETS:
                test_rows.append({
                    "KS": ks, "target": tgt,
                    "y": float(ks_data[ks].loc[dt, tgt]),
                    "pred": float(r[f"{tgt}_pred"]),
                })

    te = pd.DataFrame(test_rows)
    for (ks, tgt), g in te.groupby(["KS", "target"]):
        r = metrics(g["y"], g["pred"])
        rows.append({"KS": ks, "target": tgt, "split": "test", **r})

    res = pd.DataFrame(rows)
    res.to_csv("metrics_train_val_test.csv", index=False, sep=";")

    print("\n=== MAPE, % (train / val / test) ===")
    piv = res.pivot_table(index=["KS", "target"], columns="split",
                          values="MAPE_%").round(2)
    print(piv[["train", "val", "test"]] if "train" in piv.columns else piv)

    print("\n=== MAE (train / val / test) ===")
    piv2 = res.pivot_table(index=["KS", "target"], columns="split",
                           values="MAE").round(3)
    print(piv2[["train", "val", "test"]] if "train" in piv2.columns else piv2)

    print("\n=== Средние по всем моделям ===")
    print(res.groupby("split")[["MAE", "RMSE", "MAPE_%"]].mean().round(3))


if __name__ == "__main__":
    main()