import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import streamlit as st

st.set_page_config(page_title="Анализ предсказаний", layout="wide")
st.title("Анализ предсказаний цены на жильё")
st.write(
    "Загрузите CSV с колонкой `prediction` или используйте готовые примеры. "
    "Базовая выборка нужна для сравнения с новой."
)

BASE_PATH = "data_samples/predictions_base.csv"
NEW_PATH = "data_samples/predictions_new.csv"


def load(uploaded, default_path):
    if uploaded is not None:
        return pd.read_csv(uploaded)
    return pd.read_csv(default_path)


def show_stats(df):
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Объектов", len(df))
    c2.metric("Среднее", f"{df['prediction'].mean():.1f}")
    c3.metric("Медиана", f"{df['prediction'].median():.1f}")
    c4.metric("Максимум", f"{df['prediction'].max():.1f}")
    st.dataframe(df["prediction"].describe().to_frame().T)


def show_quality(df):
    if "price" in df.columns:
        err = df["prediction"] - df["price"]
        mae = err.abs().mean()
        rmse = float(np.sqrt((err ** 2).mean()))
        st.write(f"Истинные цены есть: MAE = {mae:.2f}, RMSE = {rmse:.2f}")


st.sidebar.header("Данные")
up_base = st.sidebar.file_uploader("Базовая выборка (CSV)", type="csv", key="base")
up_new = st.sidebar.file_uploader("Новая выборка (CSV)", type="csv", key="new")
st.sidebar.caption("Если файл не загружен, берётся пример из data_samples/.")

base = load(up_base, BASE_PATH)
new = load(up_new, NEW_PATH)

for name, df in (("базовой", base), ("новой", new)):
    if "prediction" not in df.columns:
        st.error(f"В {name} выборке нет колонки prediction.")
        st.stop()

tab_base, tab_new, tab_cmp = st.tabs(["Базовая", "Новая", "Сравнение"])

with tab_base:
    show_stats(base)
    show_quality(base)
    fig, ax = plt.subplots()
    ax.hist(base["prediction"], bins=40, color="steelblue")
    ax.set_xlabel("Предсказанная цена")
    ax.set_ylabel("Число объектов")
    ax.set_title("Распределение предсказаний")
    st.pyplot(fig)

with tab_new:
    show_stats(new)
    show_quality(new)
    fig, ax = plt.subplots()
    ax.hist(new["prediction"], bins=40, color="darkorange")
    ax.set_xlabel("Предсказанная цена")
    ax.set_ylabel("Число объектов")
    ax.set_title("Распределение предсказаний")
    st.pyplot(fig)

with tab_cmp:
    st.subheader("Сравнение распределений")
    fig, ax = plt.subplots()
    upper = max(base["prediction"].quantile(0.99), new["prediction"].quantile(0.99))
    bins = np.linspace(0, upper, 40)
    ax.hist(base["prediction"], bins=bins, alpha=0.6, density=True, label="Базовая")
    ax.hist(new["prediction"], bins=bins, alpha=0.6, density=True, label="Новая")
    ax.set_xlabel("Предсказанная цена (до 99-го процентиля)")
    ax.set_ylabel("Плотность")
    ax.legend()
    st.pyplot(fig)

    fig, ax = plt.subplots()
    ax.boxplot([base["prediction"], new["prediction"]],
               tick_labels=["Базовая", "Новая"], showfliers=False)
    ax.set_ylabel("Предсказанная цена")
    st.pyplot(fig)

    summary = pd.DataFrame({
        "Базовая": base["prediction"].describe(),
        "Новая": new["prediction"].describe(),
    })
    summary["Разница, %"] = (summary["Новая"] / summary["Базовая"] - 1) * 100
    st.dataframe(summary.round(2))

    shift = new["prediction"].mean() / base["prediction"].mean() - 1
    st.write(f"Среднее предсказание в новой выборке отличается на {shift * 100:.1f}%.")
