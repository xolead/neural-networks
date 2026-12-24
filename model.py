import numpy as np
import pandas as pd
import lightgbm as lgb
from config import TARGETS, LAGS


# ---------- Признаки ----------

def build_features(ks_data):
    """Long-format фичи для всех КС вместе. Строка = (DateTime, KS)."""
    frames = []
    for ks, df in ks_data.items():
        d = df.copy()
        d["KS"] = ks
        d["hour"] = d.index.hour
        d["dayofweek"] = d.index.dayofweek
        d["is_weekend"] = (d["dayofweek"] >= 5).astype(int)
        d["month"] = d.index.month

        for lag in LAGS:
            d[f"P_in_lag_{lag}"] = d["P_in"].shift(lag)
            d[f"P_out_lag_{lag}"] = d["P_out"].shift(lag)

        for tgt in TARGETS:
            daily_mean = d[tgt].resample("D").mean().shift(1)
            daily_std = d[tgt].resample("D").std().shift(1)
            d[f"{tgt}_prev_day_mean"] = daily_mean.reindex(d.index, method="ffill")
            d[f"{tgt}_prev_day_std"] = daily_std.reindex(d.index, method="ffill")

        frames.append(d.reset_index())

    result = pd.concat(frames, ignore_index=True)

    # Кросс-КС признаки: значения других КС на t-24
    cross = []
    for ks, df in ks_data.items():
        c = df[["P_in", "P_out"]].shift(24).copy()
        c.columns = [f"{ks}_{t}_lag24" for t in TARGETS]
        cross.append(c)
    cross_df = pd.concat(cross, axis=1).reset_index()
    result = result.merge(cross_df, on="DateTime", how="left")
    return result


def get_feature_cols(df):
    exclude = {"DateTime", "KS", "P_in", "P_out"}
    return [c for c in df.columns if c not in exclude]


# ---------- Обучение ----------

def train_models(feats, ks_list=None, val_frac=0.10, verbose=True):
    """
    8 моделей: (KS, 'P_in') и (KS, 'P_out') для каждой КС.
    Валидация — последние val_frac истории каждой КС (без shuffle).
    Возвращает (models, feature_cols), где models[(ks, target)] = LGBMRegressor.
    """
    if ks_list is None:
        ks_list = sorted(feats["KS"].unique())
    feature_cols = get_feature_cols(feats)
    models = {}

    for ks in ks_list:
        sub = feats[feats["KS"] == ks].sort_values("DateTime").reset_index(drop=True)
        if len(sub) < 500:
            print(f"[!] {ks}: мало данных ({len(sub)} строк), пропускаем")
            continue

        n_val = max(48, int(len(sub) * val_frac))
        train_part = sub.iloc[:-n_val]
        val_part = sub.iloc[-n_val:]

        for target in TARGETS:
            tr = train_part.dropna(subset=[target])
            va = val_part.dropna(subset=[target])

            model = lgb.LGBMRegressor(
                n_estimators=500,
                learning_rate=0.05,
                num_leaves=31,
                min_child_samples=20,
                subsample=0.8,
                colsample_bytree=0.8,
                random_state=42,
                verbose=-1,
            )
            if len(va) > 0:
                model.fit(
                    tr[feature_cols], tr[target],
                    eval_set=[(va[feature_cols], va[target])],
                    callbacks=[lgb.early_stopping(50, verbose=False)],
                )
            else:
                model.fit(tr[feature_cols], tr[target])

            models[(ks, target)] = model
            if verbose:
                n_trees = model.best_iteration_ or model.n_estimators
                print(f"   {ks} / {target}: обучено, деревьев={n_trees}")

    return models, feature_cols


# ---------- Прогноз ----------

def predict_day(models, ks_data, target_date, feature_cols):
    """Прогноз 24×2 на дату target_date для всех КС. 96 строк."""
    target_date = pd.Timestamp(target_date).normalize()
    hours = pd.date_range(target_date, periods=24, freq="h")
    rows = []

    for ks, df in ks_data.items():
        if (ks, "P_in") not in models:
            continue

        for h in hours:
            feat = {
                "hour": h.hour,
                "dayofweek": h.dayofweek,
                "is_weekend": int(h.dayofweek >= 5),
                "month": h.month,
            }

            for lag in LAGS:
                t = h - pd.Timedelta(hours=lag)
                for tgt in TARGETS:
                    feat[f"{tgt}_lag_{lag}"] = (
                        float(df.loc[t, tgt]) if t in df.index else np.nan
                    )

            prev_start = (h - pd.Timedelta(days=1)).normalize()
            prev_end = prev_start + pd.Timedelta(hours=23)
            prev = df.loc[prev_start:prev_end]
            for tgt in TARGETS:
                if len(prev) > 0:
                    feat[f"{tgt}_prev_day_mean"] = float(prev[tgt].mean())
                    feat[f"{tgt}_prev_day_std"] = float(prev[tgt].std())
                else:
                    feat[f"{tgt}_prev_day_mean"] = np.nan
                    feat[f"{tgt}_prev_day_std"] = np.nan

            t24 = h - pd.Timedelta(hours=24)
            for other_ks, other_df in ks_data.items():
                for tgt in TARGETS:
                    feat[f"{other_ks}_{tgt}_lag24"] = (
                        float(other_df.loc[t24, tgt]) if t24 in other_df.index else np.nan
                    )

            X = pd.DataFrame([feat]).reindex(columns=feature_cols)
            row = {"DateTime": h, "KS": ks}
            for tgt in TARGETS:
                row[f"{tgt}_pred"] = float(models[(ks, tgt)].predict(X)[0])
            rows.append(row)

    return pd.DataFrame(rows)


# ---------- Важность признаков (для отладки) ----------

def feature_importance(models, feature_cols, ks, target, top_n=10):
    m = models[(ks, target)]
    imp = pd.Series(m.feature_importances_, index=feature_cols)
    return imp.sort_values(ascending=False).head(top_n)