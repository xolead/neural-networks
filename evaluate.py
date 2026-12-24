import numpy as np
import pandas as pd
from data_loader import load_all
from model import build_features, train_models, predict_day


def mape(y_true, y_pred):
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    mask = np.abs(y_true) > 1e-6          # защита от деления на ~0
    return float(np.mean(np.abs((y_true[mask] - y_pred[mask]) / y_true[mask])) * 100)


def main():
    ks_data = load_all()
    if not ks_data:
        print("Нет данных")
        return

    max_dt = max(df.index.max() for df in ks_data.values())
    test_start = (max_dt - pd.Timedelta(days=30)).normalize()

    train_data = {ks: df[df.index < test_start] for ks, df in ks_data.items()}
    feats = build_features(train_data)
    models, fcols = train_models(feats, ks_list=list(train_data.keys()), verbose=False)

    errs = []
    naive = []

    for d in pd.date_range(test_start, max_dt.normalize(), freq="D"):
        preds = predict_day(models, ks_data, d, fcols)
        for _, r in preds.iterrows():
            ks, dt = r["KS"], r["DateTime"]
            if dt not in ks_data[ks].index:
                continue
            for tgt in ("P_in", "P_out"):
                a = float(ks_data[ks].loc[dt, tgt])
                p = float(r[f"{tgt}_pred"])
                errs.append({"KS": ks, "target": tgt,
                             "y": a, "pred": p,
                             "err": p - a, "abs": abs(p - a)})

                # наивный baseline: значение сутки назад
                t24 = dt - pd.Timedelta(hours=24)
                if t24 in ks_data[ks].index:
                    naive.append({"KS": ks, "target": tgt,
                                  "abs": abs(float(ks_data[ks].loc[t24, tgt]) - a)})

    e = pd.DataFrame(errs)
    nv = pd.DataFrame(naive)

    print("\n=== Тест: последние 30 дней ===")
    print(f"{'KS':6s} {'target':6s} {'MAE':>8s} {'RMSE':>8s} {'MAPE,%':>8s} {'MAE_naive':>10s}")
    for ks in sorted(e["KS"].unique()):
        for tgt in ("P_in", "P_out"):
            s = e[(e["KS"] == ks) & (e["target"] == tgt)]
            n = nv[(nv["KS"] == ks) & (nv["target"] == tgt)]
            mae = s["abs"].mean()
            rmse = (s["err"] ** 2).mean() ** 0.5
            mp = mape(s["y"], s["pred"])
            nmae = n["abs"].mean() if len(n) else float("nan")
            print(f"{ks:6s} {tgt:6s} {mae:8.3f} {rmse:8.3f} {mp:8.2f} {nmae:10.3f}")

    # Средние по всем КС/таргетам — для проверки порога «среднее ≤ 3%»
    per = e.groupby(["KS", "target"]).apply(
        lambda g: mape(g["y"], g["pred"]), include_groups=False
    )
    print(f"\nСредний MAPE по всем моделям: {per.mean():.2f}%")
    print(f"Максимальный MAPE по моделям: {per.max():.2f}%")


if __name__ == "__main__":
    main()