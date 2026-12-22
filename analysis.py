"""Аттестация 2. Предиктивное обслуживание: модели, оценка, прогноз, нейросеть."""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    fbeta_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.utils.class_weight import compute_sample_weight

ROOT = Path(__file__).resolve().parent
DATA_CANDIDATES = [
    ROOT / "data" / "predictive_maintenance_clean.csv",
    Path("data/predictive_maintenance_clean.csv"),
    Path("predictive_maintenance_clean.csv"),
]
REPORTS = ROOT / "reports"
RANDOM_STATE = 42
BETA = 2.0

BASE_FEATURES = [
    "mean_temperature",
    "max_temperature",
    "std_temperature",
    "mean_vibration",
    "max_vibration",
    "std_vibration",
    "mean_power",
    "max_power",
    "std_power",
]


def find_data() -> Path:
    for path in DATA_CANDIDATES:
        if path.exists():
            return path
    raise FileNotFoundError(
        "Не найден predictive_maintenance_clean.csv. Положите файл в папку data/ рядом с ноутбуком."
    )


def clean_machine_id(value) -> str:
    text = str(value).strip()
    try:
        number = float(text)
    except ValueError:
        return text
    if number.is_integer():
        return str(int(number))
    return text


def load_raw() -> pd.DataFrame:
    df = pd.read_csv(find_data())
    df = df.rename(columns={"observation_hour": "hour"})
    df["hour"] = pd.to_datetime(df["hour"], utc=True)
    df["machine_id"] = df["machine_id"].map(clean_machine_id)
    df["failure_next_24h"] = df["failure_next_24h"].astype(int)
    for col in BASE_FEATURES:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    return df.sort_values(["machine_id", "hour"]).reset_index(drop=True)


def add_features(df: pd.DataFrame) -> pd.DataFrame:
    """Признаки только из прошлого и текущего часа. Будущее не используется."""
    out = df.copy()
    for col in ("mean_temperature", "mean_vibration", "mean_power"):
        grouped = out.groupby("machine_id", sort=False)[col]
        lag = grouped.shift(1)
        out[f"{col}_lag1"] = lag
        out[f"{col}_delta"] = out[col] - lag
        out[f"{col}_roll6"] = grouped.transform(lambda s: s.rolling(6, min_periods=1).mean())
        past = grouped.shift(1)
        base = past.groupby(out["machine_id"]).transform(
            lambda s: s.expanding(min_periods=5).mean()
        )
        base_std = past.groupby(out["machine_id"]).transform(
            lambda s: s.expanding(min_periods=5).std()
        )
        out[f"{col}_z"] = (out[col] - base) / base_std.replace(0, np.nan)

    out["temp_x_vib"] = out["mean_temperature"] * out["mean_vibration"]
    out["max_temp_x_std_vib"] = out["max_temperature"] * out["std_vibration"]
    out["instability_index"] = (
        out["std_temperature"] * out["std_vibration"] * out["std_power"]
    )
    for col in BASE_FEATURES:
        for lag in range(1, 6):
            out[f"{col}_w{lag}"] = out.groupby("machine_id", sort=False)[col].shift(lag)
    return out


DYNAMIC_FEATURES = [
    "mean_temperature_lag1",
    "mean_temperature_delta",
    "mean_temperature_roll6",
    "mean_temperature_z",
    "mean_vibration_lag1",
    "mean_vibration_delta",
    "mean_vibration_roll6",
    "mean_vibration_z",
    "mean_power_lag1",
    "mean_power_delta",
    "mean_power_roll6",
    "mean_power_z",
    "temp_x_vib",
    "max_temp_x_std_vib",
    "instability_index",
]
EXTENDED_FEATURES = BASE_FEATURES + DYNAMIC_FEATURES
WINDOW_FEATURES = BASE_FEATURES + [
    f"{col}_w{lag}" for col in BASE_FEATURES for lag in range(1, 6)
]


def chronological_split(df: pd.DataFrame):
    """60% / 20% / 20% по времени, а не случайно.

    Соседние часы одной машины почти одинаковы. Случайное разбиение
    помещает «двойников» и в обучение, и в тест и завышает качество.
    Пропорции задания при этом сохраняются.
    """
    ordered = df.sort_values(["hour", "machine_id"]).reset_index(drop=True)
    n = len(ordered)
    train_end = int(n * 0.60)
    eval_end = int(n * 0.80)
    return (
        ordered.iloc[:train_end].copy(),
        ordered.iloc[train_end:eval_end].copy(),
        ordered.iloc[eval_end:].copy(),
    )


def make_models() -> dict:
    return {
        "logreg": Pipeline(
            [
                ("imputer", SimpleImputer(strategy="median")),
                ("scaler", StandardScaler()),
                (
                    "model",
                    LogisticRegression(
                        max_iter=1000,
                        class_weight="balanced",
                        random_state=RANDOM_STATE,
                    ),
                ),
            ]
        ),
        "knn": Pipeline(
            [
                ("imputer", SimpleImputer(strategy="median")),
                ("scaler", StandardScaler()),
                ("model", KNeighborsClassifier(n_neighbors=25, weights="distance")),
            ]
        ),
        "random_forest": Pipeline(
            [
                ("imputer", SimpleImputer(strategy="median")),
                (
                    "model",
                    RandomForestClassifier(
                        n_estimators=300,
                        max_depth=12,
                        min_samples_leaf=5,
                        class_weight="balanced_subsample",
                        random_state=RANDOM_STATE,
                        n_jobs=-1,
                    ),
                ),
            ]
        ),
        "hist_gb": Pipeline(
            [
                ("imputer", SimpleImputer(strategy="median")),
                (
                    "model",
                    HistGradientBoostingClassifier(
                        max_iter=250,
                        learning_rate=0.08,
                        max_depth=6,
                        class_weight="balanced",
                        random_state=RANDOM_STATE,
                    ),
                ),
            ]
        ),
        "mlp": Pipeline(
            [
                ("imputer", SimpleImputer(strategy="median")),
                ("scaler", StandardScaler()),
                (
                    "model",
                    MLPClassifier(
                        hidden_layer_sizes=(64, 32),
                        activation="relu",
                        alpha=1e-4,
                        learning_rate_init=1e-3,
                        max_iter=200,
                        early_stopping=True,
                        validation_fraction=0.15,
                        n_iter_no_change=12,
                        random_state=RANDOM_STATE,
                    ),
                ),
            ]
        ),
    }


def fit_model(pipe: Pipeline, x_train, y_train, name: str):
    if name == "mlp":
        weights = compute_sample_weight("balanced", y_train)
        pipe.fit(x_train, y_train, model__sample_weight=weights)
    else:
        pipe.fit(x_train, y_train)
    return pipe


def best_fbeta_threshold(y_true, proba, beta: float = BETA) -> float:
    precision, recall, thresholds = precision_recall_curve(y_true, proba)
    if len(thresholds) == 0:
        return 0.5
    beta2 = beta ** 2
    scores = (1 + beta2) * precision[:-1] * recall[:-1] / (
        beta2 * precision[:-1] + recall[:-1] + 1e-12
    )
    return float(thresholds[int(np.nanargmax(scores))])


def binary_metrics(y_true, proba, threshold: float) -> dict:
    pred = (proba >= threshold).astype(int)
    return {
        "threshold": float(threshold),
        "roc_auc": float(roc_auc_score(y_true, proba)) if pd.Series(y_true).nunique() > 1 else np.nan,
        "pr_auc": float(average_precision_score(y_true, proba)),
        "precision": float(precision_score(y_true, pred, zero_division=0)),
        "recall": float(recall_score(y_true, pred, zero_division=0)),
        "f2": float(fbeta_score(y_true, pred, beta=BETA, zero_division=0)),
        "alerts": int(pred.sum()),
        "alert_rate": float(pred.mean()),
        "positives": int(np.sum(y_true)),
    }


def metrics_at_budget(y_true, proba, quantile: float = 0.90) -> dict:
    """Сравнение моделей при одинаковом бюджете: верхние 10% риска."""
    threshold = float(np.quantile(proba, quantile))
    pred = (np.asarray(proba) >= threshold).astype(int)
    return {
        "budget_threshold": threshold,
        "precision_at_10": float(precision_score(y_true, pred, zero_division=0)),
        "recall_at_10": float(recall_score(y_true, pred, zero_division=0)),
        "alerts_at_10": int(pred.sum()),
    }


def rule_score(train: pd.DataFrame, frame: pd.DataFrame) -> np.ndarray:
    cols = ["max_temperature", "std_temperature", "max_vibration", "std_vibration", "max_power"]
    parts = []
    for col in cols:
        ref = np.sort(train[col].dropna().to_numpy())
        values = frame[col].to_numpy()
        ranks = np.searchsorted(ref, values, side="right") / max(len(ref), 1)
        parts.append(ranks)
    return np.vstack(parts).mean(axis=0)


def evaluate_feature_sets(train, evaluation):
    y_train = train["failure_next_24h"]
    y_eval = evaluation["failure_next_24h"]
    feature_sets = {
        "base": BASE_FEATURES,
        "extended": EXTENDED_FEATURES,
        "window6": WINDOW_FEATURES,
    }
    plan = []
    for model_name in ("logreg", "knn", "random_forest", "hist_gb", "mlp"):
        plan.append((model_name, "base"))
        plan.append((model_name, "extended"))
    plan.append(("logreg", "window6"))
    plan.append(("mlp", "window6"))

    rows = []
    fitted = {}
    for model_name, set_name in plan:
        features = feature_sets[set_name]
        pipe = make_models()[model_name]
        fit_model(pipe, train[features], y_train, model_name)
        proba = pipe.predict_proba(evaluation[features])[:, 1]
        budget = metrics_at_budget(y_eval, proba, 0.90)
        f2_threshold = best_fbeta_threshold(y_eval, proba)
        f2_view = binary_metrics(y_eval, proba, f2_threshold)
        metrics = {
            "model": model_name,
            "features": set_name,
            "n_features": len(features),
            "roc_auc": float(roc_auc_score(y_eval, proba)),
            "pr_auc": float(average_precision_score(y_eval, proba)),
            "precision_at_10": budget["precision_at_10"],
            "recall_at_10": budget["recall_at_10"],
            "f2_at_unconstrained": f2_view["f2"],
            "alert_rate_at_f2": f2_view["alert_rate"],
        }
        rows.append(metrics)
        fitted[(model_name, set_name)] = (pipe, proba, features)
        print(
            f"{model_name:14} {set_name:10} PR-AUC={metrics['pr_auc']:.3f} "
            f"ROC-AUC={metrics['roc_auc']:.3f} "
            f"P@10%={metrics['precision_at_10']:.3f} R@10%={metrics['recall_at_10']:.3f}"
        )
    table = pd.DataFrame(rows).sort_values(
        ["precision_at_10", "pr_auc", "roc_auc"], ascending=False
    ).reset_index(drop=True)
    return table, fitted


def random_split_inflation(featured: pd.DataFrame) -> dict:
    """Показывает, насколько случайное 60/40 завышает ROC-AUC у случайного леса."""
    y = featured["failure_next_24h"]
    x = featured[BASE_FEATURES]
    x_train, x_test, y_train, y_test = train_test_split(
        x, y, test_size=0.40, random_state=RANDOM_STATE, stratify=y
    )
    pipe = make_models()["random_forest"]
    fit_model(pipe, x_train, y_train, "random_forest")
    proba = pipe.predict_proba(x_test)[:, 1]
    return {
        "roc_auc": float(roc_auc_score(y_test, proba)),
        "pr_auc": float(average_precision_score(y_test, proba)),
    }


def permutation_importance_table(pipe, frame, features, y, n_repeats=4):
    rng = np.random.default_rng(RANDOM_STATE)
    x = frame[features]
    baseline = average_precision_score(y, pipe.predict_proba(x)[:, 1])
    rows = []
    for col in features:
        drops = []
        for _ in range(n_repeats):
            shuffled = x.copy()
            shuffled[col] = rng.permutation(shuffled[col].to_numpy())
            score = average_precision_score(y, pipe.predict_proba(shuffled)[:, 1])
            drops.append(baseline - score)
        rows.append(
            {
                "feature": col,
                "pr_auc_drop": float(np.mean(drops)),
                "pr_auc_drop_std": float(np.std(drops)),
            }
        )
    return (
        pd.DataFrame(rows).sort_values("pr_auc_drop", ascending=False).reset_index(drop=True),
        baseline,
    )


def signal_comments(machine_rows: pd.DataFrame, train: pd.DataFrame) -> str:
    checks = [
        ("mean_temperature", "температура выше обычной для парка: проверить охлаждение, трение и нагрузку"),
        ("std_temperature", "температура нестабильна: режим скачет, даже если среднее выглядит нормально"),
        ("mean_vibration", "повышена вибрация: проверить подшипники, балансировку и крепления"),
        ("std_vibration", "вибрация нестабильна: возможен зарождающийся механический дефект"),
        ("mean_power", "повышено энергопотребление: возможна перегрузка или рост трения"),
        ("std_power", "энергопотребление нестабильно"),
    ]
    notes = []
    for col, text in checks:
        if machine_rows[col].median() > train[col].quantile(0.75):
            notes.append(text)
    if not notes:
        notes.append(
            "ни один сенсор не выделяется по отдельности: балл складывается из слабой комбинации признаков"
        )
    return "; ".join(notes)


def build_recommendations(forecast_x, proba, threshold, train) -> pd.DataFrame:
    view = forecast_x.copy()
    view["risk_proba"] = proba
    view["alert"] = (view["risk_proba"] >= threshold).astype(int)
    rows = []
    for machine_id, part in view.groupby("machine_id"):
        rows.append(
            {
                "machine_id": machine_id,
                "hours": int(len(part)),
                "alerts": int(part["alert"].sum()),
                "max_proba": float(part["risk_proba"].max()),
                "mean_proba": float(part["risk_proba"].mean()),
                "что_проверить": signal_comments(part, train),
                "первая_тревога": part.loc[part["alert"] == 1, "hour"].min(),
            }
        )
    recs = pd.DataFrame(rows)
    alert_counts = recs.loc[recs["alerts"] > 0, "alerts"]
    high_cut = int(alert_counts.quantile(0.75)) if len(alert_counts) else 1
    high_cut = max(high_cut, 2)

    def priority(alerts: int) -> str:
        if alerts >= high_cut and alerts > 0:
            return "высокий"
        if alerts > 0:
            return "средний"
        return "плановый"

    recs["priority"] = recs["alerts"].map(priority)
    order = {"высокий": 0, "средний": 1, "плановый": 2}
    recs["priority_rank"] = recs["priority"].map(order)
    recs = recs.sort_values(
        ["priority_rank", "alerts", "max_proba"], ascending=[True, False, False]
    ).drop(columns="priority_rank")
    return recs.reset_index(drop=True)


def save_plots(train, evaluation, forecast, table, best_proba, best_threshold, y_eval, importance):
    REPORTS.mkdir(parents=True, exist_ok=True)
    sns.set_theme(style="whitegrid")
    plt.rcParams["font.family"] = "DejaVu Sans"
    plt.rcParams["axes.unicode_minus"] = False

    fig, ax = plt.subplots(figsize=(7, 4))
    counts = pd.concat([train, evaluation, forecast])["failure_next_24h"].value_counts().sort_index()
    ax.bar(
        ["Нет отказа", "Отказ в следующие 24 ч"],
        [int(counts.get(0, 0)), int(counts.get(1, 0))],
        color=["#4C78A8", "#F58518"],
    )
    ax.set_title("Баланс целевой переменной, весь датасет")
    ax.set_ylabel("Количество часов")
    fig.tight_layout()
    fig.savefig(REPORTS / "01_class_balance.png", dpi=140)
    plt.close(fig)

    parts = []
    for name, frame in (("train", train), ("eval", evaluation), ("forecast", forecast)):
        tmp = frame.copy()
        tmp["split"] = name
        parts.append(tmp)
    daily = (
        pd.concat(parts, ignore_index=True)
        .set_index("hour")
        .groupby([pd.Grouper(freq="W"), "split"])["failure_next_24h"]
        .mean()
        .reset_index()
    )
    fig, ax = plt.subplots(figsize=(9, 4))
    for name, color in (("train", "#4C78A8"), ("eval", "#54A24B"), ("forecast", "#E45756")):
        part = daily[daily["split"] == name]
        ax.plot(part["hour"], part["failure_next_24h"], label=name, color=color)
    ax.set_title("Доля отказов по неделям и разбиение 60/20/20")
    ax.set_ylabel("Доля failure_next_24h")
    ax.legend()
    fig.tight_layout()
    fig.savefig(REPORTS / "02_failure_rate_by_split.png", dpi=140)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(8, 4.8))
    plot_df = table.copy()
    plot_df["label"] = plot_df["model"] + " / " + plot_df["features"]
    sns.barplot(data=plot_df, y="label", x="precision_at_10", color="#4C78A8", ax=ax)
    ax.axvline(float(evaluation["failure_next_24h"].mean()), color="#E45756", ls="--", label="базовая доля отказов")
    ax.set_title("Точность среди 10% самых рискованных часов (eval)")
    ax.set_xlabel("Precision@10%")
    ax.set_ylabel("")
    ax.legend()
    fig.tight_layout()
    fig.savefig(REPORTS / "03_precision_at_10.png", dpi=140)
    plt.close(fig)

    precision, recall, _ = precision_recall_curve(y_eval, best_proba)
    pred = (best_proba >= best_threshold).astype(int)
    fig, ax = plt.subplots(figsize=(6, 5))
    ax.plot(recall, precision, color="#4C78A8", label="модель")
    ax.axhline(float(y_eval.mean()), color="#E45756", ls="--", label="базовая доля")
    ax.scatter(
        [recall_score(y_eval, pred)],
        [precision_score(y_eval, pred, zero_division=0)],
        color="#F58518",
        zorder=3,
        label="рабочий порог, бюджет 10%",
    )
    ax.set_xlabel("Recall")
    ax.set_ylabel("Precision")
    ax.set_title("PR-кривая выбранной модели на eval")
    ax.legend()
    fig.tight_layout()
    fig.savefig(REPORTS / "04_pr_curve_best.png", dpi=140)
    plt.close(fig)

    cm = confusion_matrix(y_eval, pred)
    fig, ax = plt.subplots(figsize=(4.6, 4))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", cbar=False, ax=ax)
    ax.set_xlabel("Предсказание")
    ax.set_ylabel("Факт")
    ax.set_xticklabels(["нет", "отказ"])
    ax.set_yticklabels(["нет", "отказ"])
    ax.set_title("Матрица ошибок на eval, бюджет 10%")
    fig.tight_layout()
    fig.savefig(REPORTS / "05_confusion_eval.png", dpi=140)
    plt.close(fig)

    top = importance.head(12).iloc[::-1]
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.barh(top["feature"], top["pr_auc_drop"], color="#4C78A8")
    ax.set_xlabel("Падение PR-AUC при перемешивании")
    ax.set_title("Важность признаков на eval")
    fig.tight_layout()
    fig.savefig(REPORTS / "06_feature_importance.png", dpi=140)
    plt.close(fig)


def population_shift(train, forecast, features) -> pd.DataFrame:
    rows = []
    for col in features:
        scale = train[col].std()
        rows.append(
            {
                "feature": col,
                "train_mean": train[col].mean(),
                "forecast_mean": forecast[col].mean(),
                "shift_in_std": (forecast[col].mean() - train[col].mean()) / scale if scale else np.nan,
            }
        )
    return pd.DataFrame(rows).sort_values("shift_in_std", key=lambda s: s.abs(), ascending=False)


def run():
    REPORTS.mkdir(parents=True, exist_ok=True)
    raw = load_raw()
    featured = add_features(raw)
    train, evaluation, forecast = chronological_split(featured)

    print("Размеры выборок")
    split_rows = []
    for name, share, frame in (
        ("train", 0.60, train),
        ("eval", 0.20, evaluation),
        ("forecast", 0.20, forecast),
    ):
        row = {
            "split": name,
            "share": share,
            "rows": len(frame),
            "failures": int(frame["failure_next_24h"].sum()),
            "failure_rate": float(frame["failure_next_24h"].mean()),
            "start": str(frame["hour"].min()),
            "end": str(frame["hour"].max()),
        }
        split_rows.append(row)
        print(
            f"{name:8} n={row['rows']:5} отказы={row['failures']:3} "
            f"доля={row['failure_rate']:.3%} {row['start']} → {row['end']}"
        )
    splits = pd.DataFrame(split_rows)

    rule_eval = rule_score(train, evaluation)
    rule_budget = metrics_at_budget(evaluation["failure_next_24h"], rule_eval)
    print(
        f"{'rule':14} {'sensors':10} PR-AUC={average_precision_score(evaluation['failure_next_24h'], rule_eval):.3f} "
        f"ROC-AUC={roc_auc_score(evaluation['failure_next_24h'], rule_eval):.3f} "
        f"P@10%={rule_budget['precision_at_10']:.3f}"
    )

    table, fitted = evaluate_feature_sets(train, evaluation)
    best = table.iloc[0]
    key = (best["model"], best["features"])
    pipe, best_proba, features = fitted[key]
    # Порог фиксируется на eval и больше не подстраивается под прогноз.
    best_threshold = float(np.quantile(best_proba, 0.90))
    eval_metrics = binary_metrics(evaluation["failure_next_24h"], best_proba, best_threshold)
    print("Выбрана модель:", key, "порог", round(best_threshold, 4))
    print("Eval:", eval_metrics)

    importance, _ = permutation_importance_table(
        pipe, evaluation, features, evaluation["failure_next_24h"]
    )
    random_metrics = random_split_inflation(featured)
    print("Случайное разбиение, random forest / base:", random_metrics)

    forecast_x = forecast.drop(columns=["failure_next_24h"])
    forecast_proba = pipe.predict_proba(forecast_x[features])[:, 1]
    recommendations = build_recommendations(forecast_x, forecast_proba, best_threshold, train)
    control = binary_metrics(forecast["failure_next_24h"], forecast_proba, best_threshold)
    shift = population_shift(train, forecast, BASE_FEATURES)

    save_plots(
        train,
        evaluation,
        forecast,
        table,
        best_proba,
        best_threshold,
        evaluation["failure_next_24h"],
        importance,
    )

    table.to_csv(REPORTS / "model_comparison.csv", index=False)
    importance.to_csv(REPORTS / "feature_importance.csv", index=False)
    recommendations.to_csv(REPORTS / "recommendations.csv", index=False)
    shift.to_csv(REPORTS / "feature_shift.csv", index=False)
    splits.to_csv(REPORTS / "splits.csv", index=False)

    pred = forecast_x[["machine_id", "hour"]].copy()
    pred["risk_proba"] = forecast_proba
    pred["alert"] = (forecast_proba >= best_threshold).astype(int)
    pred.to_csv(REPORTS / "forecast_predictions.csv", index=False)

    summary = {
        "best_model": str(best["model"]),
        "best_features": str(best["features"]),
        "threshold": best_threshold,
        "eval": eval_metrics,
        "forecast_control": control,
        "rule_precision_at_10": rule_budget["precision_at_10"],
        "rule_pr_auc": float(average_precision_score(evaluation["failure_next_24h"], rule_eval)),
        "random_split": random_metrics,
        "high_priority_machines": int((recommendations["priority"] == "высокий").sum()),
        "medium_priority_machines": int((recommendations["priority"] == "средний").sum()),
        "planned_machines": int((recommendations["priority"] == "плановый").sum()),
        "forecast_alerts": int(pred["alert"].sum()),
        "base_rate_eval": float(evaluation["failure_next_24h"].mean()),
    }
    print(summary)
    print(table.to_string(index=False))
    print(importance.head(8).to_string(index=False))
    print(recommendations.head(12).to_string(index=False))
    print("контроль прогноза", control)
    return {
        "raw_rows": len(raw),
        "train": train,
        "evaluation": evaluation,
        "forecast": forecast,
        "splits": splits,
        "table": table,
        "best_key": key,
        "pipe": pipe,
        "features": features,
        "best_proba": best_proba,
        "best_threshold": best_threshold,
        "eval_metrics": eval_metrics,
        "importance": importance,
        "recommendations": recommendations,
        "control": control,
        "shift": shift,
        "summary": summary,
        "pred": pred,
        "random_metrics": random_metrics,
    }


if __name__ == "__main__":
    run()
