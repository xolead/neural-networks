import streamlit as st
import pandas as pd
from data_loader import load_all
from model import build_features, train_models, predict_day


st.set_page_config(page_title="Прогноз давления КС", layout="wide")
st.title("Прогноз P_in / P_out на сутки — КС-15/16/17/19")

@st.cache_data
def get_data():
    return load_all()

@st.cache_resource
def get_models():
    ks_data = get_data()
    feats = build_features(ks_data)
    models, fcols = train_models(feats, ks_list=list(ks_data.keys()), verbose=False)
    return models, fcols

ks_data = get_data()
if not ks_data:
    st.error("Нет данных в data/")
    st.stop()

models, fcols = get_models()

st.subheader("Данные")
for ks, df in ks_data.items():
    st.write(f"**{ks}**: {df.index.min().date()} — {df.index.max().date()}, {len(df)} часов")

default_date = (max(df.index.max() for df in ks_data.values()) + pd.Timedelta(days=1)).date()
target_date = st.date_input("Дата прогноза", value=default_date)

if st.button("Спрогнозировать", type="primary"):
    with st.spinner("Считаем..."):
        preds = predict_day(models, ks_data, target_date, fcols)
    st.success(f"Готово. Строк: {len(preds)}")

    for ks in preds["KS"].unique():
        st.subheader(ks)
        sub = preds[preds["KS"] == ks][["DateTime", "P_in_pred", "P_out_pred"]].copy()
        sub["DateTime"] = sub["DateTime"].dt.strftime("%H:%M")
        st.dataframe(sub, use_container_width=True)

    csv = preds.to_csv(index=False, sep=";").encode("utf-8")
    st.download_button("Скачать CSV", csv,
                       f"predictions_{target_date}.csv", "text/csv")