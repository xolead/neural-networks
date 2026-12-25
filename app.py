import re
import io
import difflib
from pathlib import Path

import streamlit as st
import openpyxl

DEFAULT_DIR = "."
SCORE_THRESHOLD = 0.45


# ============================================================
# 1. Нормализация текста
# ============================================================

def normalize_text(s):
    if s is None:
        return ""
    s = str(s)
    s = re.sub(r"<br\s*/?>", " ", s, flags=re.I)
    s = re.sub(r"гра\s*д\.", "град.", s, flags=re.I)
    s = re.sub(r"\brад\.", "град.", s, flags=re.I)
    s = re.sub(r"\bвяз\s+кость\b", "вязкость", s, flags=re.I)
    s = re.sub(
        r"ТТТ[-\s]*(\d{2})\.?\s*(\d{2})\.?\s*(\d{2})-(\d{2})",
        lambda m: f"ТТТ-{m.group(1)}.{m.group(2)}.{m.group(3)}-{m.group(4)}",
        s,
    )
    s = re.sub(r"\b(KC[UV])\s*T\s*-", r"\1 T-", s)
    s = re.sub(r",\s*,+", ",", s)
    s = re.sub(r"\s+,", ",", s)
    s = re.sub(r",(?=\S)", ", ", s)
    s = re.sub(r"[ \t]+", " ", s)
    return s.strip(" ,;\t\n")


_SPEC_KEYWORDS = (
    "бесшовн", "электросварн", "стальн", "обсадн", "бурильн",
    "насосно-компрессорн", "нкт", "горячедеформ", "холоднодеформ",
    "оцинкован", "водогазопровод", "профильн",
)


def _starts_spec_after_труба(tail):
    m = re.match(r"(?i)труб[аы]\s+(.+)", tail)
    if not m:
        return False
    rest = m.group(1).strip()
    if re.match(r"^\d", rest):
        return True
    if re.match(r"^И\d", rest):
        return True
    low = rest.lower()
    return any(low.startswith(kw) for kw in _SPEC_KEYWORDS)


def split_variants(raw):
    if raw is None:
        return []
    s = normalize_text(raw)
    if not s:
        return []

    parts = re.split(r"(?i)\s+или\s+|\n+", s)
    out = []
    for part in parts:
        part = part.strip(" ,;")
        if not part:
            continue
        positions = [0]
        for m in re.finditer(r"(?i)(?=Труб[аы]\s)", part):
            if m.start() == 0:
                continue
            if _starts_spec_after_труба(part[m.start():]):
                positions.append(m.start())
        positions.append(len(part))

        for a, b in zip(positions, positions[1:]):
            chunk = part[a:b].strip(" ,;")
            if chunk:
                out.append(chunk)
    return out


# ============================================================
# 2. Парсеры признаков
# ============================================================

def parse_dims(s):
    s = str(s).lower().replace("ё", "е")
    s = re.sub(r"[xх×]", "x", s)
    out = []
    comma_spans = []

    for m in re.finditer(r"(\d{2,4})\s*x\s*(\d{1,3})\s*,\s*(\d{1,3})(?!\d)", s):
        d = int(m.group(1))
        s1, s2 = m.group(2), m.group(3)
        out.append((d, int(s1)))
        out.append((d, int(s2)))
        try:
            out.append((d, float(f"{s1}.{s2}")))
        except ValueError:
            pass
        comma_spans.append(m.span())

    for m in re.finditer(r"(\d{2,4})\s*x\s*(\d{1,3}(?:[.,]\d+)?)", s):
        if any(a <= m.start() < b for a, b in comma_spans):
            continue
        d = int(m.group(1))
        wf = float(m.group(2).replace(",", "."))
        out.append((d, int(wf) if wf.is_integer() else wf))

    seen = set()
    result = []
    for d, w in out:
        key = (d, round(float(w), 3))
        if key not in seen:
            seen.add(key)
            result.append((d, w if isinstance(w, int)
                           or not float(w).is_integer() else int(w)))
    return result


def parse_type(s):
    """Тип трубы. Порядок важен: обсадная/НКТ — до бесшовная,
    потому что обсадные и НКТ обычно бесшовные, и в тексте могут
    идти как «Труба обсадная бесшовная …»."""
    s = str(s).lower()
    if "обсадн" in s:
        return "обсадная"
    if "нкт" in s or "насосно-компрессорн" in s:
        return "НКТ"
    if "бесшов" in s or "б/ш" in s or re.search(r"\bбш\b", s):
        return "бесшовная"
    if "электросвар" in s or "э/с" in s:
        return "электросварная"
    return None


def parse_group(s):
    s = str(s).lower()
    for pat in (r"групп[аы]?\s*(\d)", r"\bи\s*(\d)\b", r"тип\s*(\d)"):
        m = re.search(pat, s)
        if m:
            return int(m.group(1))
    return None


def parse_strength(s):
    m = re.search(r"\bк\s*(\d{2})\b", str(s).lower())
    return f"K{m.group(1)}" if m else None


def parse_steel(s):
    s = str(s).lower()
    for st in ["09г2с", "13хфа", "17г1с", "345"]:
        if st in s:
            return st
    if re.search(r"\b20\b", s):
        return "20"
    return None


def parse_standards(s):
    s = str(s).lower()
    return sorted(set(re.findall(r"(?:гост|ту)\s*[0-9][0-9a-zа-я.\-]*", s)))


def parse_coating(s):
    s = str(s).lower()
    flags = []
    if "наружн" in s:
        flags.append("наружное")
    if "внутрен" in s:
        flags.append("внутреннее")
    if "усиленн" in s:
        flags.append("усиленное")
    if "трехслой" in s or "трехслойн" in s:
        flags.append("3-слойное")
    if re.search(r"конструкция\s*№?\s*1", s):
        flags.append("констр1")
    if "стандарт-80" in s or "стандарт 80" in s:
        flags.append("СТАНДАРТ-80")
    if "вапк" in s:
        flags.append("ВАПк")
    return sorted(set(flags))


def parse_features(s):
    return {
        "dims": parse_dims(s),
        "type": parse_type(s),
        "group": parse_group(s),
        "strength": parse_strength(s),
        "steel": parse_steel(s),
        "standards": parse_standards(s),
        "coating": parse_coating(s),
    }


def looks_like_pipe_spec(text):
    if not text:
        return False
    if parse_dims(text):
        return True
    low = text.lower()
    return any(kw in low for kw in _SPEC_KEYWORDS)


# ============================================================
# 3. Похожесть
# ============================================================

def norm(s):
    s = str(s).lower().replace("ё", "е")
    s = re.sub(r"[xх×]", "x", s)
    s = re.sub(r"[^a-zа-я0-9x]+", " ", s)
    return re.sub(r"\s+", " ", s).strip()


def set_sim(a, b):
    if not a or not b:
        return None
    sa, sb = set(a), set(b)
    return len(sa & sb) / max(len(sa), len(sb))


def feature_score(qf, cf):
    total_w, score = 0.0, 0.0
    for key, w in [("type", 0.25), ("group", 0.15),
                   ("strength", 0.20), ("steel", 0.15)]:
        qv, cv = qf.get(key), cf.get(key)
        if qv is not None and cv is not None:
            total_w += w
            if qv == cv:
                score += w
    cs = set_sim(qf.get("coating"), cf.get("coating"))
    if cs is not None:
        total_w += 0.15
        score += 0.15 * cs
    if qf.get("standards") and cf.get("standards"):
        total_w += 0.10
        if set(qf["standards"]) & set(cf["standards"]):
            score += 0.10
    return (score / total_w) if total_w else 0.5


def fuzzy(a, b):
    return difflib.SequenceMatcher(None, norm(a), norm(b)).ratio()


def token_sim(a, b):
    ta, tb = set(norm(a).split()), set(norm(b).split())
    if not ta or not tb:
        return 0.0
    return len(ta & tb) / len(ta | tb)


def fmt_dims(dims):
    return ", ".join(f"{d}x{w}" for d, w in dims) if dims else "—"


def _dims_equal(a, b, tol=0.01):
    return int(a[0]) == int(b[0]) and abs(float(a[1]) - float(b[1])) < tol


# ============================================================
# 4. Загрузка
# ============================================================

def detect_year(name):
    m = re.search(r"(19|20)\d{2}", str(name))
    return m.group(0) if m else "?"


def parse_sheet(ws, year=None, sheet=None):
    rows_raw = list(ws.iter_rows(values_only=True))
    if not rows_raw:
        return []

    header_row = None
    name_col = 0
    repl_col = 1
    for i, r in enumerate(rows_raw[:10]):
        if not r:
            continue
        nc = rc = None
        for j, cell in enumerate(r):
            cs = str(cell).lower() if cell else ""
            if nc is None and ("наименование" in cs or "мтр" in cs
                                or "назван" in cs):
                nc = j
            if "замен" in cs or "аналог" in cs:
                rc = j
        if nc is not None and rc is not None:
            header_row, name_col, repl_col = i, nc, rc
            break
    if header_row is None:
        return []

    rows = []
    for row_idx, r in enumerate(rows_raw[header_row + 1:],
                                 start=header_row + 2):
        if not r or len(r) <= max(name_col, repl_col):
            continue
        if not r[name_col] or not r[repl_col]:
            continue
        src = normalize_text(r[name_col])
        if not src:
            continue

        variants = split_variants(r[repl_col])
        variants = [v for v in variants if looks_like_pipe_spec(v)]
        if not variants:
            continue

        seen = set()
        uniq = []
        for v in variants:
            if v not in seen:
                seen.add(v)
                uniq.append(v)
        variants = uniq

        row_id = f"{year or ''}|{sheet or ''}|{row_idx}"

        for v in variants:
            rows.append({
                "source": src,
                "replacement": v,
                "all_variants": variants,
                "row_id": row_id,
                "year": year,
                "sheet": sheet,
            })
    return rows


def _prepare_candidates(raw_rows):
    out = []
    for r in raw_rows:
        out.append({
            **r,
            "_src_feat": parse_features(r["source"]),
            "_repl_feat": parse_features(r["replacement"]),
        })
    return out


def _load_workbook_bytes(data, filename):
    wb = openpyxl.load_workbook(io.BytesIO(data), data_only=True)
    year = detect_year(filename)
    rows = []
    for sn in wb.sheetnames:
        rows.extend(parse_sheet(wb[sn], year=year, sheet=sn))
    return rows


@st.cache_data(show_spinner="Загружаю справочники…")
def load_uploads_cached(files_data):
    rows = []
    for name, _size, data in files_data:
        rows.extend(_load_workbook_bytes(data, name))
    return _prepare_candidates(rows)


@st.cache_data(show_spinner="Загружаю справочники…")
def load_dir_cached(dir_path, files_sig):
    rows = []
    for name, _mtime in files_sig:
        p = Path(dir_path) / name
        try:
            wb = openpyxl.load_workbook(p, data_only=True)
            year = detect_year(name)
            for sn in wb.sheetnames:
                rows.extend(parse_sheet(wb[sn], year=year, sheet=sn))
        except Exception:
            continue
    return _prepare_candidates(rows)


def scan_dir(dir_path):
    p = Path(dir_path)
    if not p.is_dir():
        return []
    out = []
    for f in sorted(p.glob("*.xlsx")):
        if f.name.startswith("~$") or f.name.endswith("_clean.xlsx"):
            continue
        try:
            out.append((f.name, f.stat().st_mtime_ns))
        except OSError:
            continue
    return out


# ============================================================
# 5. Подбор
# ============================================================

def find_matches(query, candidates, top_n=5):
    q = str(query).strip()
    if not q:
        return {"status": "empty", "message": "Введите запрос.",
                "query": q, "matches": []}

    qf = parse_features(q)
    qdims = qf["dims"]

    # Группируем по каноническому source
    by_source = {}
    for c in candidates:
        key = norm(c["source"])
        by_source.setdefault(key, []).append(c)

    scored = []
    for skey, group in by_source.items():
        best = None
        # locations: {(year, sheet): set(row_id)} — считаем СТРОКИ, не пары
        locations = {}

        for c in group:
            loc = (c["year"], c["sheet"])
            locations.setdefault(loc, set()).add(c["row_id"])

            for field, feat_key in [("source", "_src_feat"),
                                     ("replacement", "_repl_feat")]:
                cf = c[feat_key]

                if qdims:
                    if not cf["dims"]:
                        continue
                    if not any(_dims_equal(qd, cd) for qd in qdims
                               for cd in cf["dims"]):
                        continue

                if qf["type"] and cf["type"] and qf["type"] != cf["type"]:
                    continue

                fs = feature_score(qf, cf)
                fz = fuzzy(q, c[field])
                ts = token_sim(q, c[field])
                score = 0.55 * fz + 0.25 * fs + 0.20 * ts
                if field == "replacement":
                    score *= 0.95

                if best is None or score > best["score"]:
                    best = {
                        "source": c["source"],
                        "replacement": c["replacement"],
                        "matched_via": field,
                        "score": score,
                        "score_fuzzy": fz,
                        "score_feature": fs,
                        "score_token": ts,
                    }

        if best is None:
            continue

        # Все уникальные варианты из всех ячеек этой группы
        variants_map = {}
        for c in group:
            for v in (c.get("all_variants") or [c["replacement"]]):
                nv = norm(v)
                if nv not in variants_map:
                    variants_map[nv] = v

        best["all_variants"] = list(variants_map.values())
        best["locations"] = {k: len(v) for k, v in locations.items()}
        best["locations_str"] = ", ".join(
            f"{y}·{s}" + (f" (×{n})" if n > 1 else "")
            for (y, s), n in sorted(best["locations"].items())
        )
        scored.append(best)

    if not scored:
        if qdims:
            msg = (f"В справочнике нет строки с размером {fmt_dims(qdims)} "
                   f"ни в наименовании, ни в замене. "
                   f"Ответ не выдан, чтобы не подменить размер.")
            return {"status": "no_size", "message": msg,
                    "query": q, "matches": []}
        return {"status": "no_match",
                "message": "Не найдено подходящих строк.",
                "query": q, "matches": []}

    scored.sort(key=lambda x: x["score"], reverse=True)
    best = scored[0]

    if best["score"] < SCORE_THRESHOLD:
        return {
            "status": "low_score",
            "message": (
                f"Недостаточно уверенное совпадение: "
                f"уверенность {best['score']*100:.0f}% "
                f"ниже порога {SCORE_THRESHOLD*100:.0f}%. "
                f"Возможно, для этого размера нет строки в справочнике. "
                f"Кандидаты ниже — для ручной проверки, не как ответ."
            ),
            "query": q,
            "matches": scored[:top_n],
        }

    return {"status": "ok", "message": "",
            "query": q, "matches": scored[:top_n]}


# ============================================================
# 6. UI
# ============================================================

def _short(s, n=60):
    s = str(s)
    return s if len(s) <= n else s[: n - 1] + "…"


def _matched_via_label(via):
    """source/replacement → человекочитаемо."""
    return {
        "source": "наименование МТР",
        "replacement": "наша замена",
    }.get(via, via)


def _score_label(score):
    """0.0–1.0 → словесная оценка для тултипа."""
    if score >= 0.85:
        return "точное совпадение"
    if score >= 0.65:
        return "хорошее совпадение"
    if score >= 0.45:
        return "слабое совпадение"
    return "неуверенное — для ручной проверки"


def _render_replacements(m, compact=False):
    variants = m.get("all_variants") or [m["replacement"]]
    matched_via = m.get("matched_via")

    if matched_via == "replacement":
        matched_norm = norm(m.get("replacement", ""))
        def is_best(v):
            return norm(v) == matched_norm
    else:
        def is_best(v):
            return False

    seen = set()
    uniq = []
    for v in variants:
        nv = norm(v)
        if nv not in seen:
            seen.add(nv)
            uniq.append(v)

    if len(uniq) == 1:
        st.code(uniq[0], language=None)
        return

    if compact:
        lines = []
        for i, v in enumerate(uniq, 1):
            marker = "✅" if is_best(v) else "  "
            lines.append(f"{marker} {i}. {v}")
        st.code("\n".join(lines), language=None)
    else:
        for i, v in enumerate(uniq, 1):
            label = (f"**Вариант {i}** ✅ (совпал с запросом)"
                     if is_best(v) else f"Вариант {i}")
            st.markdown(label)
            st.code(v, language=None)

    if matched_via == "replacement":
        st.caption(f"Вариантов: {len(uniq)}. ✅ — совпал с запросом.")
    else:
        st.caption(f"Вариантов: {len(uniq)}. Все равнозначны — "
                   f"запрос совпал с наименованием МТР.")


def show_results(res):
    status = res["status"]
    matches = res["matches"]

    if status in ("empty", "no_match", "no_size"):
        st.warning(res["message"])
        return

    if status == "low_score":
        st.warning(res["message"])
        if matches:
            st.markdown(f"#### Кандидаты для ручной проверки "
                        f"(топ-{len(matches)})")
            for i, m in enumerate(matches, 1):
                n_var = len(set(m.get("all_variants") or [m["replacement"]]))
                via_short = "МТР" if m["matched_via"] == "source" else "замена"
                title = (f"{i}. Уверенность {m['score']*100:.0f}% · "
                         f"{m['locations_str']} · "
                         f"совпало с: {via_short} · "
                         f"{_short(m['source'])}"
                         + (f" · {n_var} вар." if n_var > 1 else ""))
                with st.expander(title, expanded=False):
                    st.caption(
                        f"Уверенность {m['score']*100:.0f}% "
                        f"({_score_label(m['score'])}). "
                        f"Разбивка: fuzzy={m['score_fuzzy']:.2f} · "
                        f"feature={m['score_feature']:.2f} · "
                        f"token={m['score_token']:.2f}"
                    )
                    d1, d2 = st.columns([2, 3])
                    with d1:
                        st.markdown("**Наименование МТР:**")
                        st.code(m["source"], language=None)
                    with d2:
                        st.markdown("**Замены:**")
                        _render_replacements(m, compact=True)
        return

    best = matches[0]

    st.markdown("### Лучшее совпадение")

    c1, c2, c3, c4 = st.columns([3, 1, 2, 2])
    with c1:
        st.markdown(f"**Запрос:** `{res['query']}`")
    with c2:
        st.metric(
            "Уверенность",
            f"{best['score']*100:.0f}%",
            help=(
                f"{_score_label(best['score'])}. "
                f"Оценка от 0 до 100%: насколько строка запроса "
                f"совпадает со строкой справочника. "
                f"100% — полное совпадение."
            ),
        )
    with c3:
        st.metric(
            "Совпало с",
            _matched_via_label(best["matched_via"]),
            help=(
                "наименование МТР — запрос совпал с колонкой "
                "«Полное наименование МТР» (клиент написал как в таблице).\n"
                "наша замена — запрос совпал с одним из вариантов колонки "
                "«Замены» (клиент сам написал замену)."
            ),
        )
    with c4:
        st.metric(
            "Найдено в",
            best["locations_str"],
            help=(
                "Файл(ы) и лист(ы), где встречается эта строка. "
                "×N — сколько строк Excel с таким наименованием."
            ),
        )

    cc1, cc2 = st.columns([2, 3])
    with cc1:
        st.markdown("**📄 Полное наименование МТР**")
        st.code(best["source"], language=None)
    with cc2:
        st.markdown("**✅ Замены из справочника**")
        _render_replacements(best, compact=False)

    if len(matches) > 1:
        st.divider()
        st.markdown(f"#### Все кандидаты (топ-{len(matches)})")
        for i, m in enumerate(matches, 1):
            n_v = len(set(m.get("all_variants") or [m["replacement"]]))
            via_short = "МТР" if m["matched_via"] == "source" else "замена"
            title = (f"{i}. {m['score']*100:.0f}% · "
                     f"{m['locations_str']} · "
                     f"по: {via_short} · "
                     f"{_short(m['source'])}"
                     + (f" · {n_v} вар." if n_v > 1 else ""))
            with st.expander(title, expanded=(i == 1)):
                st.caption(
                    f"Уверенность {m['score']*100:.0f}% "
                    f"({_score_label(m['score'])}). "
                    f"Разбивка: fuzzy={m['score_fuzzy']:.2f} · "
                    f"feature={m['score_feature']:.2f} · "
                    f"token={m['score_token']:.2f}"
                )
                d1, d2 = st.columns([2, 3])
                with d1:
                    st.markdown("**Наименование МТР:**")
                    st.code(m["source"], language=None)
                with d2:
                    st.markdown("**Замены:**")
                    _render_replacements(m, compact=True)


def _on_hist_pick():
    picked = st.session_state.get("hist_pick_key")
    if picked and picked != "—":
        st.session_state.query_text = picked
        st.session_state.auto_run = True


def main():
    st.set_page_config(page_title="Подбор трубы", page_icon="🔧", layout="wide")
    st.title("MVP: подбор трубы по номенклатуре")

    with st.sidebar:
        st.header("Справочники")
        uploaded = st.file_uploader("Excel-файлы", type=["xlsx"],
                                     accept_multiple_files=True)
        st.caption("или папка на диске")
        dir_input = st.text_input("Папка", value=DEFAULT_DIR)

        candidates = None
        if uploaded:
            files_data = tuple((f.name, f.size, f.getvalue())
                               for f in uploaded)
            try:
                candidates = load_uploads_cached(files_data)
            except Exception as e:
                st.error(f"Ошибка загрузки: {e}")
                candidates = []
        elif dir_input:
            dp = Path(dir_input)
            if dp.is_dir():
                files_sig = scan_dir(dir_input)
                if files_sig:
                    try:
                        candidates = load_dir_cached(dir_input,
                                                      tuple(files_sig))
                        st.caption(f"Файлов: {len(files_sig)}")
                    except Exception as e:
                        st.error(f"Ошибка загрузки: {e}")
                        candidates = []
                else:
                    st.warning("В папке нет xlsx-файлов")
                    candidates = []
            else:
                st.error(f"Папка не найдена: {dir_input}")
                candidates = []

        if not candidates:
            st.info("👈 Загрузите Excel-файлы")
            return

        stats = {}
        for c in candidates:
            key = (c["year"], c["sheet"])
            stats[key] = stats.get(key, 0) + 1
        sources = sorted(stats.keys())
        if not sources:
            st.warning("Нет данных")
            return

        unique_sources = len(set(norm(c["source"]) for c in candidates))
        unique_rows = len(set(c["row_id"] for c in candidates))

        st.divider()
        st.subheader("Источники")
        selected_sources = st.multiselect(
            "Показывать",
            options=sources,
            default=sources,
            format_func=lambda x: f"{x[0]} · {x[1]} ({stats[x]})",
        )
        if not selected_sources:
            st.warning("Ничего не выбрано")
            return
        st.caption(f"Пар: {len(candidates)} · "
                   f"строк Excel: {unique_rows} · "
                   f"уникальных источников: {unique_sources}")

    selected_set = set(selected_sources)
    filtered = [c for c in candidates
                if (c["year"], c["sheet"]) in selected_set]
    if not filtered:
        st.info("По выбранным источникам нет данных")
        return

    for k, v in [("history", []), ("query_text", ""), ("results_cache", {}),
                 ("auto_run", False), ("candidates_sig", None)]:
        if k not in st.session_state:
            st.session_state[k] = v

    current_sig = (len(candidates), tuple(sources))
    if st.session_state.candidates_sig != current_sig:
        st.session_state.results_cache = {}
        st.session_state.candidates_sig = current_sig

    col_h, col_q = st.columns([1, 4])
    with col_h:
        if st.session_state.history:
            st.selectbox("История", ["—"] + st.session_state.history,
                          key="hist_pick_key", on_change=_on_hist_pick)
        else:
            st.caption("История пуста")

    with col_q:
        st.text_area(
            "Запрос клиента", key="query_text", height=100,
            placeholder="Труба электросварная 159х6 ГОСТ 10704-91 В-09Г2С-12 ГОСТ 10705-80",
        )

    run_clicked = st.button("Подобрать", type="primary")
    should_run = run_clicked or st.session_state.auto_run
    st.session_state.auto_run = False

    current_q = st.session_state.query_text.strip()
    if not current_q:
        st.info("Введите запрос и нажмите «Подобрать»")
        return

    filter_key = tuple(sorted(selected_sources))
    cache_key = (current_q, filter_key)
    if cache_key in st.session_state.results_cache:
        show_results(st.session_state.results_cache[cache_key])
        return

    if not should_run:
        st.caption(f"Пар для поиска: {len(filtered)}. Нажмите «Подобрать».")
        return

    with st.spinner("Подбираю…"):
        res = find_matches(current_q, filtered, top_n=5)

    st.session_state.results_cache[cache_key] = res
    if len(st.session_state.results_cache) > 100:
        oldest = next(iter(st.session_state.results_cache))
        del st.session_state.results_cache[oldest]

    if current_q not in st.session_state.history:
        st.session_state.history.insert(0, current_q)
        st.session_state.history = st.session_state.history[:20]

    show_results(res)


if __name__ == "__main__":
    main()