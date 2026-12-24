import os, platform, time, gc
import pandas as pd
import lightgbm as lgb
from config import KS_LIST, TARGETS
from data_loader import load_all
from model import build_features, get_feature_cols

try:
    import psutil
    HAS_PSUTIL = True
except ImportError:
    HAS_PSUTIL = False

def rss_mb():
    if HAS_PSUTIL:
        return psutil.Process(os.getpid()).memory_info().rss / 1024**2
    return None

def main():
    print("=== Оборудование ===")
    print("OS:", platform.platform())
    print("Processor:", platform.processor())
    print("Python:", platform.python_version())
    print("CPU logical cores:", os.cpu_count())
    if HAS_PSUTIL:
        freq = psutil.cpu_freq()
        if freq:
            print(f"CPU freq: {freq.max:.0f} MHz (max)")
        vm = psutil.virtual_memory()
        print(f"RAM total: {vm.total/1024**3:.1f} GB")
    else:
        print("psutil не установлен (pip install psutil) — часть инфо недоступна")
    print("GPU: не используется (обучение на CPU, LightGBM CPU)")

    gc.collect()
    mem_start = rss_mb()

    t0 = time.perf_counter()
    ks_data = load_all(KS_LIST)
    t_load = time.perf_counter() - t0
    print(f"\nЗагрузка данных: {t_load:.2f} с, память после: {rss_mb():.0f} MB")

    t0 = time.perf_counter()
    feats = build_features(ks_data)
    t_feat = time.perf_counter() - t0
    print(f"Построение признаков: {t_feat:.2f} с, строк: {len(feats)}, признаков: {len(get_feature_cols(feats))}")

    fcols = get_feature_cols(feats)
    per_model = []
    peak_mem = rss_mb() or 0
    t_train_total = 0.0

    for ks in KS_LIST:
        if ks not in ks_data:
            continue
        sub = feats[feats["KS"] == ks].sort_values("DateTime").reset_index(drop=True)
        n_val = max(48, int(len(sub) * 0.10))
        train_part, val_part = sub.iloc[:-n_val], sub.iloc[-n_val:]

        for tgt in TARGETS:
            tr = train_part.dropna(subset=[tgt])
            va = val_part.dropna(subset=[tgt])

            model = lgb.LGBMRegressor(
                n_estimators=500, learning_rate=0.05, num_leaves=31,
                min_child_samples=20, subsample=0.8, colsample_bytree=0.8,
                random_state=42, verbose=-1,
            )
            t1 = time.perf_counter()
            if len(va) > 0:
                # совместимо со старым и новым API LightGBM
                try:
                    model.fit(tr[fcols], tr[tgt], eval_X=va[fcols], eval_y=va[tgt],
                              callbacks=[lgb.early_stopping(50, verbose=False)])
                except TypeError:
                    model.fit(tr[fcols], tr[tgt], eval_set=[(va[fcols], va[tgt])],
                              callbacks=[lgb.early_stopping(50, verbose=False)])
            else:
                model.fit(tr[fcols], tr[tgt])
            dt = time.perf_counter() - t1
            t_train_total += dt

            mem_now = rss_mb()
            if mem_now:
                peak_mem = max(peak_mem, mem_now)

            trees = getattr(model, "best_iteration_", None) or model.n_estimators
            per_model.append({
                "KS": ks, "target": tgt,
                "train_sec": round(dt, 2),
                "trees": int(trees),
                "rows_train": len(tr), "rows_val": len(va),
                "early_stopping": bool(len(va) > 0 and getattr(model, "best_iteration_", None)),
            })
            print(f"  {ks} / {tgt}: {dt:.2f} с, деревьев={trees}, train={len(tr)}, val={len(va)}")

    print("\n=== Итог ===")
    print(f"Всего моделей: {len(per_model)}")
    print(f"Время обучения всех моделей: {t_train_total:.2f} с ({t_train_total/60:.2f} мин)")
    print(f"Время всего пайплайна (load+feat+train): {t_load + t_feat + t_train_total:.2f} с ({(t_load + t_feat + t_train_total)/60:.2f} мин)")
    if peak_mem:
        print(f"Пиковая RSS-память процесса: {peak_mem:.0f} MB (старт: {mem_start:.0f} MB)")
    pd.DataFrame(per_model).to_csv("training_profile.csv", index=False, sep=";")
    print("Детали сохранены в training_profile.csv")

if __name__ == "__main__":
    main()