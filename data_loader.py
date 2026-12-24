import pandas as pd
from pathlib import Path
from config import DATA_DIR, KS_LIST


def _num(s):
    return pd.to_numeric(
        s.astype(str).str.replace(",", ".", regex=False)
         .replace({"NULL": None, "null": None, "": None}),
        errors="coerce",
    )


def load_ks(ks, data_dir=DATA_DIR):
    path = Path(data_dir) / f"{ks}P_in_out.csv"
    if not path.exists():
        print(f"[!] Нет файла: {path}")
        return None

    df = pd.read_csv(path, sep=";")
    df.columns = [c.strip() for c in df.columns]

    dt_col = next((c for c in df.columns if c.lower() == "datetime"), None)
    if dt_col is None:
        print(f"[!] Нет колонки DateTime в {path}")
        return None

    df["DateTime"] = pd.to_datetime(df[dt_col], errors="coerce")
    df = df.dropna(subset=["DateTime"])

    for col in ("P_in", "P_out"):
        if col in df.columns:
            df[col] = _num(df[col])
        else:
            print(f"[!] Нет колонки {col} в {path}")
            return None

    df = df[["DateTime", "P_in", "P_out"]].drop_duplicates("DateTime")
    df = df.sort_values("DateTime").set_index("DateTime")

    full = pd.date_range(df.index.min(), df.index.max(), freq="h")
    df = df.reindex(full)
    # Если в файле только чётные часы — линейно интерполируем.
    # Для честного прогноза нечётных часов см. README (раздел «Ограничения»).
    df = df.interpolate(method="time").ffill().bfill()
    df.index.name = "DateTime"
    return df


def load_all(ks_list=None, data_dir=DATA_DIR):
    if ks_list is None:
        ks_list = KS_LIST
    out = {}
    for ks in ks_list:
        df = load_ks(ks, data_dir)
        if df is not None:
            out[ks] = df
    return out