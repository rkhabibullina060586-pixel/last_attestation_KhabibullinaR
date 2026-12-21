"""
Веб-приложение для предиктивного обслуживания оборудования.
Итоговая аттестация. Университет «Иннополис».
Хабибуллина Римма.
"""

import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score, average_precision_score, precision_score
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
import joblib
from pathlib import Path

# Определение путей к папкам проекта
ROOT = Path(__file__).resolve().parent

DATA_PATH = ROOT / "data" / "predictive_maintenance_clean.csv"

REPORTS = ROOT / "reports"
REPORTS.mkdir(parents=True, exist_ok=True)



# ROOT = Path(__file__).resolve().parent
#
# REPORTS = ROOT / "reports"
# REPORTS.mkdir(parents=True, exist_ok=True)

st.set_page_config(page_title="Предиктивное обслуживание", layout="wide")

st.title("Веб-приложение: Прогнозирование отказов оборудования")
st.markdown("**Тема:** Машиностроение — предиктивное обслуживание на основе IoT-телеметрии")
st.markdown("**Автор:** Хабибуллина Римма | Итоговая аттестация, Университет «Иннополис»")

# Загрузка данных
# Загрузка данных
@st.cache_data
def load_data():
    if not DATA_PATH.exists():
        st.error(f"Файл данных не найден: {DATA_PATH}")
        st.stop()

    df = pd.read_csv(DATA_PATH)
    df = df.rename(columns={"observation_hour": "hour"})
    df["hour"] = pd.to_datetime(df["hour"], utc=True)
    df["failure_next_24h"] = df["failure_next_24h"].astype(int)

    return df

df = load_data()

FEATURES = [
    "mean_temperature", "max_temperature", "std_temperature",
    "mean_vibration", "max_vibration", "std_vibration",
    "mean_power", "max_power", "std_power",
]

tab1, tab2, tab3, tab4 = st.tabs(["Обзор данных", "Модель и метрики", "Прогноз по новым данным", "Выводы"])

with tab1:
    st.header("Обзор данных и витрина")
    st.write(f"Количество наблюдений: **{len(df)}** | Машин: **{df['machine_id'].nunique()}** | Доля отказов: **{df['failure_next_24h'].mean():.1%}**")
    
    col1, col2 = st.columns(2)
    with col1:
        st.subheader("Распределение целевой переменной")
        fig, ax = plt.subplots()
        df["failure_next_24h"].value_counts().plot(kind="bar", ax=ax, color=["#4CAF50", "#F44336"])
        ax.set_xticklabels(["Нет отказа", "Отказ в 24ч"])
        st.pyplot(fig)
    with col2:
        st.subheader("Пример признаков")
        st.dataframe(df[FEATURES + ["failure_next_24h"]].describe().round(2))
    
    st.subheader("Корреляция признаков")
    corr = df[FEATURES + ["failure_next_24h"]].corr()
    fig, ax = plt.subplots(figsize=(8, 6))
    sns.heatmap(corr, annot=True, fmt=".2f", cmap="coolwarm", ax=ax)
    st.pyplot(fig)

with tab2:
    st.header("Обучение модели и оценка качества")
    st.info("Используется хронологическое разбиение 60/20/20. Модель: HistGradientBoostingClassifier (устойчива к дисбалансу).")
    
    if st.button("Обучить / переобучить модель"):
        with st.spinner("Обучение..."):
            # Хронологический сплит
            ordered = df.sort_values("hour").reset_index(drop=True)
            n = len(ordered)
            train = ordered.iloc[:int(n*0.6)]
            eval_df = ordered.iloc[int(n*0.6):int(n*0.8)]
            
            X_train = train[FEATURES]
            y_train = train["failure_next_24h"]
            X_eval = eval_df[FEATURES]
            y_eval = eval_df["failure_next_24h"]
            
            model = Pipeline([
                ("imputer", SimpleImputer(strategy="median")),
                ("scaler", StandardScaler()),
                ("clf", HistGradientBoostingClassifier(max_iter=100, learning_rate=0.1, random_state=42, class_weight="balanced"))
            ])
            model.fit(X_train, y_train)
            
            proba = model.predict_proba(X_eval)[:, 1]
            roc = roc_auc_score(y_eval, proba)
            pr = average_precision_score(y_eval, proba)
            
            # Precision@10%
            thr = np.quantile(proba, 0.9)
            pred = (proba >= thr).astype(int)
            prec10 = precision_score(y_eval, pred, zero_division=0)
            
            st.session_state["model"] = model
            st.session_state["metrics"] = {"ROC-AUC": roc, "PR-AUC": pr, "Precision@10%": prec10, "Базовая доля": y_eval.mean()}
            joblib.dump(model, REPORTS / "model.joblib")
            st.success("Модель обучена и сохранена.")
    
    if "metrics" in st.session_state:
        m = st.session_state["metrics"]
        cols = st.columns(4)
        cols[0].metric("ROC-AUC", f"{m['ROC-AUC']:.3f}")
        cols[1].metric("PR-AUC", f"{m['PR-AUC']:.3f}")
        cols[2].metric("Precision@10%", f"{m['Precision@10%']:.3f}")
        cols[3].metric("Базовая доля отказов", f"{m['Базовая доля']:.1%}")
        st.caption("Precision@10% — точность среди 10% самых рискованных часов (практический бюджет службы ТО).")
    else:
        st.warning("Нажмите кнопку выше, чтобы обучить модель и увидеть метрики.")

with tab3:
    st.header("Прогноз для новых показаний датчиков")
    st.markdown("Введите усреднённые показания за час. Модель вернёт вероятность отказа в ближайшие 24 часа.")
    
    col1, col2, col3 = st.columns(3)
    with col1:
        mean_temp = st.number_input("Средняя температура", value=70.0, step=1.0)
        max_temp = st.number_input("Макс. температура", value=85.0, step=1.0)
        std_temp = st.number_input("Стд. температура", value=5.0, step=0.1)
    with col2:
        mean_vib = st.number_input("Средняя вибрация", value=2.5, step=0.1)
        max_vib = st.number_input("Макс. вибрация", value=3.5, step=0.1)
        std_vib = st.number_input("Стд. вибрация", value=0.5, step=0.05)
    with col3:
        mean_pow = st.number_input("Средняя мощность", value=1.5, step=0.1)
        max_pow = st.number_input("Макс. мощность", value=2.0, step=0.1)
        std_pow = st.number_input("Стд. мощность", value=0.1, step=0.01)
    
    if st.button("Сделать прогноз"):
        if "model" not in st.session_state:
            st.error("Сначала обучите модель на вкладке «Модель и метрики».")
        else:
            input_data = pd.DataFrame([[
                mean_temp, max_temp, std_temp,
                mean_vib, max_vib, std_vib,
                mean_pow, max_pow, std_pow
            ]], columns=FEATURES)
            proba = st.session_state["model"].predict_proba(input_data)[0, 1]
            st.metric("Вероятность отказа в ближайшие 24 часа", f"{proba:.1%}")
            if proba > 0.05:
                st.warning("Рекомендация: поставить машину в приоритет на осмотр.")
            else:
                st.success("Риск низкий. Плановый осмотр по графику.")

with tab4:
    st.header("Выводы и рекомендации")
    st.markdown("""
    **Основные результаты:**
    - Задача: бинарная классификация риска отказа оборудования в ближайшие 24 часа по часовым агрегатам телеметрии.
    - Данные сильно несбалансированы (~3% положительного класса).
    - Лучшие модели (HistGradientBoosting, Random Forest) дают прирост по Precision@10% относительно базовой доли, но абсолютное качество остаётся умеренным.
    - На следующем временном окне качество может снижаться — модель не рекомендуется как единственный критерий остановки линии.
    
    **Практическая ценность:**
    - Формирование очереди машин на осмотр (приоритизация).
    - Вспомогательный инструмент для службы ТО и главного механика.
    - Возможность дообучения на новых данных и добавления сырых сигналов (вибрация, спектрограммы) для нейросетей.
    
    **Рекомендации для организации:**
    - Использовать модель как фильтр для плановых осмотров.
    - Собирать больше размеченных отказов и сырых временных рядов.
    - Комбинировать с экспертными правилами и вибродиагностикой.
    """)

st.sidebar.header("О проекте")
st.sidebar.info("""
Это веб-версия итогового проекта.
Полный анализ, сравнение моделей, feature engineering и рекомендации — в ноутбуке `predictive_maintenance_attestation2.ipynb` и файле `analysis.py`.
""")
st.sidebar.markdown("**Технологии:** Streamlit, Scikit-Learn, Pandas")
st.sidebar.markdown("**Формат:** Витрина данных + работа с моделью через веб")
