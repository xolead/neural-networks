import re
import sys
from pathlib import Path
import openpyxl
from openpyxl import Workbook


def normalize_text(s):
    """Только текстовый шум. Бизнес-смысл не трогаем."""
    if s is None:
        return ""
    s = str(s)

    # <br> — это примечание внутри того же варианта (напр. «Допуск...»),
    # а НЕ разделитель вариантов. Склеиваем в пробел.
    s = re.sub(r"<br\s*/?>", " ", s, flags=re.I)

    # Типографские опечатки
    s = re.sub(r"гра\s*д\.", "град.", s, flags=re.I)
    s = re.sub(r"\brад\.", "град.", s, flags=re.I)       # латинская r
    s = re.sub(r"\bвяз\s+кость\b", "вязкость", s, flags=re.I)

    # Шифр ТТТ с пробелом внутри: ТТТ-01.02 .04-01 → ТТТ-01.02.04-01
    s = re.sub(
        r"ТТТ[-\s]*(\d{2})\.?\s*(\d{2})\.?\s*(\d{2})-(\d{2})",
        lambda m: f"ТТТ-{m.group(1)}.{m.group(2)}.{m.group(3)}-{m.group(4)}",
        s,
    )

    # KCU/KCV T-60 без пробела перед T
    s = re.sub(r"\b(KC[UV])\s*T\s*-", r"\1 T-", s)

    # Запятые: двойные, пробел перед запятой, отсутствие пробела после
    s = re.sub(r",\s*,+", ",", s)
    s = re.sub(r"\s+,", ",", s)
    s = re.sub(r",(?=\S)", ", ", s)

    # Пробелы и хвостовые разделители
    s = re.sub(r"[ \t]+", " ", s)
    s = s.strip(" ,;\t\n")
    return s


def split_variants(raw):
    """Разбить ячейку «Замены» на отдельные варианты.

    Разделители:
    - явное «или»
    - склейка «…2020Труба …» (без разделителя)
    <br> варианты НЕ разделяет.
    """
    if raw is None:
        return []
    s = normalize_text(raw)
    if not s:
        return []

    parts = re.split(r"(?i)\s+или\s+", s)

    out = []
    for part in parts:
        part = part.strip(" ,;")
        if not part:
            continue
        # Склейка: новая «Труба…» начинает новый вариант
        chunks = re.split(r"(?=Труб[аы]\s)", part)
        for ch in chunks:
            ch = ch.strip(" ,;")
            if ch:
                out.append(ch)
    return out


def main():
    src_path = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("2022год_НГП.xlsx")
    if not src_path.exists():
        print(f"Файл не найден: {src_path}")
        return

    wb = openpyxl.load_workbook(src_path, data_only=True)
    ws = wb.active

    out = Workbook()
    ws_out = out.active
    ws_out.title = "Нормализовано"
    ws_out.append([
        "Исходное наименование", "Исходные замены",
        "Нормализованное наименование", "Нормализованные замены",
        "Варианты замен",
    ])

    # Только реальные аномалии данных
    ws_chk = out.create_sheet("Ручная проверка")
    ws_chk.append(["Строка", "Наименование", "Замены", "Причина"])

    for idx, row in enumerate(ws.iter_rows(min_row=2, values_only=True), start=2):
        if len(row) < 2:
            continue
        src_raw, repl_raw = row[0], row[1]
        if not src_raw and not repl_raw:
            continue

        src = normalize_text(src_raw)
        repl = normalize_text(repl_raw)
        variants = split_variants(repl_raw)

        ws_out.append([
            str(src_raw or "").strip(),
            str(repl_raw or "").strip(),
            src, repl,
            "\n".join(variants),
        ])

        # Аномалии — только то, что мешает использовать строку
        problems = []
        if not src:
            problems.append("пустое наименование")
        if not variants:
            problems.append("нет ни одного варианта замены")
        if problems:
            ws_chk.append([idx, src, repl, "; ".join(problems)])

    out_path = src_path.with_name(src_path.stem + "_clean.xlsx")
    out.save(out_path)
    print(f"Готово: {out_path}")
    print(f"  строк нормализовано: {ws_out.max_row - 1}")
    print(f"  на ручную проверку:  {ws_chk.max_row - 1}")


if __name__ == "__main__":
    main()