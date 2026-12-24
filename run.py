import argparse
import pandas as pd
from config import KS_LIST, OUTPUT_DIR
from data_loader import load_all
from model import build_features, train_models, predict_day, feature_importance


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--date", type=str, default=None,
                   help="Дата прогноза YYYY-MM-DD. По умолчанию — день после последних данных.")
    p.add_argument("--ks", nargs="+", default=KS_LIST)
    args = p.parse_args()

    print("1. Загрузка данных...")
    ks_data = load_all(args.ks)
    if not ks_data:
        print("Нет данных. Положите КС-*P_in_out.csv в data/")
        return
    for ks, df in ks_data.items():
        print(f"   {ks}: {len(df)} строк, {df.index.min()} — {df.index.max()}")

    print("2. Признаки...")
    feats = build_features(ks_data)

    print("3. Обучение (8 моделей: 4 КС × 2 таргета)...")
    models, feature_cols = train_models(feats, ks_list=list(ks_data.keys()))
    print(f"   Готово. Признаков: {len(feature_cols)}")

    target_date = (pd.Timestamp(args.date) if args.date
                   else max(df.index.max() for df in ks_data.values()) + pd.Timedelta(days=1))
    print(f"4. Прогноз на {target_date.date()}")

    preds = predict_day(models, ks_data, target_date, feature_cols)
    out = OUTPUT_DIR / f"predictions_{target_date.date()}.csv"
    preds.to_csv(out, index=False, sep=";")
    print(f"Готово: {out}  ({len(preds)} строк = {len(ks_data)} КС × 24 часа)")
    print(preds.head(8).to_string(index=False))

    # Печатаем топ-5 признаков по каждой КС, чтобы было видно, что модель учит
    print("\nТоп-5 признаков по каждой КС (P_in):")
    for ks in ks_data.keys():
        if (ks, "P_in") in models:
            imp = feature_importance(models, feature_cols, ks, "P_in", top_n=5)
            print(f"  {ks}: " + ", ".join(f"{k}={v:.0f}" for k, v in imp.items()))


if __name__ == "__main__":
    main()