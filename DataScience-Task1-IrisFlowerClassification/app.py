"""Iris Flower Classification dashboard (Streamlit).

Run from the project folder:   streamlit run app.py
The dashboard only LOADS the model and metrics created by the notebook.
It never trains a model.
"""
from __future__ import annotations

import json
import math
from numbers import Real
from pathlib import Path

import altair as alt
import joblib
import pandas as pd
import sklearn
import streamlit as st
from sklearn.datasets import load_iris

PROJECT_DIR = Path(__file__).resolve().parent
MODEL_PATH = PROJECT_DIR / "models" / "iris_model.joblib"
METRICS_PATH = PROJECT_DIR / "outputs" / "model_metrics.json"

FEATURES = ["sepal_length", "sepal_width", "petal_length", "petal_width"]
LABELS = {
    "sepal_length": "Sepal length (cm)",
    "sepal_width": "Sepal width (cm)",
    "petal_length": "Petal length (cm)",
    "petal_width": "Petal width (cm)",
}
SPECIES = ["setosa", "versicolor", "virginica"]
# One fixed colour per species, matching the notebook charts.
COLOURS = {"setosa": "#7b52c4", "versicolor": "#d07a1f", "virginica": "#1f8a70"}
DEFAULTS = {"sepal_length": 5.8, "sepal_width": 3.0, "petal_length": 4.3, "petal_width": 1.3}
MAX_CM = 30.0  # anything above this is certainly a typing or unit error

RUN_NOTEBOOK_MESSAGE = (
    "Please run all cells of **VaibhavZipare_Task1.ipynb** first. "
    "It trains the model and creates the files this page needs."
)


# ---------------------------------------------------------------- core logic
def load_model(path: Path = MODEL_PATH):
    """Load the saved pipeline. Raise a helpful error if it does not exist.

    Only load model files you created yourself: joblib files can run code.
    """
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(
            f"Model not found at {path}. Run VaibhavZipare_Task1.ipynb first."
        )
    return joblib.load(path)


def validate_measurements(values) -> list[float]:
    """Return the four measurements as floats, or raise ValueError."""
    values = list(values)
    if len(values) != len(FEATURES):
        raise ValueError(f"Expected {len(FEATURES)} measurements, got {len(values)}.")
    cleaned = []
    for name, value in zip(FEATURES, values):
        label = LABELS[name]
        if value is None or isinstance(value, bool) or not isinstance(value, Real):
            raise ValueError(f"{label} must be a number.")
        value = float(value)
        if not math.isfinite(value):
            raise ValueError(f"{label} must be a finite number.")
        if not 0 < value <= MAX_CM:
            raise ValueError(f"{label} must be above 0 and at most {MAX_CM:g} cm.")
        cleaned.append(value)
    return cleaned


def predict_species(model, sepal_length, sepal_width, petal_length, petal_width):
    """Predict the species of one flower.

    Returns (species_name, probabilities). probabilities is a dict
    {species: value}, or None if the model cannot estimate probabilities.
    """
    row = validate_measurements([sepal_length, sepal_width, petal_length, petal_width])
    frame = pd.DataFrame([row], columns=FEATURES)  # same column names as training
    species = SPECIES[int(model.predict(frame)[0])]
    probabilities = None
    if hasattr(model, "predict_proba"):
        scores = model.predict_proba(frame)[0]
        probabilities = {SPECIES[int(c)]: float(p) for c, p in zip(model.classes_, scores)}
    return species, probabilities


def load_data() -> pd.DataFrame:
    iris = load_iris()
    frame = pd.DataFrame(iris.data, columns=FEATURES)
    frame["species"] = [str(iris.target_names[t]) for t in iris.target]
    return frame


def load_metrics() -> dict | None:
    if not METRICS_PATH.is_file():
        return None
    try:
        return json.loads(METRICS_PATH.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None


@st.cache_resource
def cached_model(path: str, modified: float):
    # "modified" is part of the cache key, so a re-run of the notebook is picked up.
    return load_model(Path(path))


# ---------------------------------------------------------------- charts
def species_colour():
    return alt.Color(
        "species:N",
        scale=alt.Scale(domain=list(COLOURS), range=list(COLOURS.values())),
        legend=alt.Legend(title="Species", orient="top"),
    )


def confusion_chart(matrix, title):
    cells = pd.DataFrame(
        [
            {"actual": SPECIES[i], "predicted": SPECIES[j], "count": count}
            for i, row in enumerate(matrix)
            for j, count in enumerate(row)
        ]
    )
    base = alt.Chart(cells).encode(
        x=alt.X("predicted:N", sort=SPECIES, title="Predicted", axis=alt.Axis(labelAngle=0)),
        y=alt.Y("actual:N", sort=SPECIES, title="Actual"),
    )
    heat = base.mark_rect(stroke="white", strokeWidth=2).encode(
        color=alt.Color("count:Q", scale=alt.Scale(range=["#eef4ee", "#1d5c41"]), legend=None),
        tooltip=["actual", "predicted", "count"],
    )
    text = base.mark_text(fontSize=15).encode(
        text="count:Q",
        color=alt.condition("datum.count > 5", alt.value("white"), alt.value("#1f2d24")),
    )
    return (heat + text).properties(title=title, height=230)


# ---------------------------------------------------------------- pages
def overview_tab(data: pd.DataFrame):
    st.subheader("Project introduction")
    st.write(
        "A supervised machine learning project that identifies an Iris flower as "
        "**Setosa**, **Versicolor** or **Virginica** from four measurements."
    )
    st.subheader("Dataset statistics")
    a, b, c, d = st.columns(4)
    a.metric("Flowers", len(data))
    b.metric("Features", len(FEATURES))
    c.metric("Species", data["species"].nunique())
    d.metric("Missing values", int(data.isna().sum().sum()))
    st.dataframe(data[FEATURES].describe().T.round(2).rename(index=LABELS), width="stretch")
    st.subheader("Machine learning workflow")
    st.markdown(
        "1. Load and inspect the data\n"
        "2. Explore it with charts\n"
        "3. Split 80:20, stratified by species\n"
        "4. Build a pipeline for each of four classifiers\n"
        "5. Choose one by 5-fold cross-validation macro F1 on training data\n"
        "6. Check it on the held-out test set\n"
        "7. Save the model and use it here"
    )


def reset_inputs():
    for name, value in DEFAULTS.items():
        st.session_state[name] = value
    st.session_state.pop("result", None)


def clear_result():
    st.session_state.pop("result", None)


def prediction_tab(data: pd.DataFrame):
    st.subheader("Flower prediction")
    if not MODEL_PATH.is_file():
        st.warning(RUN_NOTEBOOK_MESSAGE)
        return
    try:
        model = cached_model(str(MODEL_PATH), MODEL_PATH.stat().st_mtime)
    except Exception as error:  # damaged file or incompatible library version
        st.error(f"The saved model could not be loaded ({error}). Run the notebook again.")
        return

    columns = st.columns(2)
    for index, name in enumerate(FEATURES):
        st.session_state.setdefault(name, DEFAULTS[name])
        columns[index % 2].number_input(
            LABELS[name], min_value=0.1, max_value=MAX_CM, step=0.1,
            format="%.1f", key=name, on_change=clear_result,
        )

    left, right, _ = st.columns([1, 1, 3])
    clicked = left.button("Predict", type="primary", width="stretch")
    right.button("Reset", on_click=reset_inputs, width="stretch")

    if clicked:
        values = [st.session_state[name] for name in FEATURES]
        try:
            species, probabilities = predict_species(model, *values)
            st.session_state["result"] = (species, probabilities, values)
        except ValueError as error:
            clear_result()
            st.error(str(error))

    if "result" not in st.session_state:
        return
    species, probabilities, values = st.session_state["result"]
    st.success(f"Predicted species: **Iris {species}**")

    outside = [
        LABELS[n] for n, v in zip(FEATURES, values)
        if not data[n].min() <= v <= data[n].max()
    ]
    if outside:
        st.warning(
            "Outside the range seen in the Iris data: " + ", ".join(outside)
            + ". Treat this prediction with caution."
        )
    if probabilities:
        table = pd.DataFrame(
            {"species": list(probabilities), "probability": list(probabilities.values())}
        )
        base = alt.Chart(table).encode(
            y=alt.Y("species:N", sort=SPECIES, title=None),
            x=alt.X("probability:Q", scale=alt.Scale(domain=[0, 1.12]),
                    axis=alt.Axis(format="%", values=[0, 0.25, 0.5, 0.75, 1]),
                    title="Estimated probability"),
        )
        bars = base.mark_bar(cornerRadiusEnd=4, height=22).encode(
            color=species_colour().legend(None),
            tooltip=["species", alt.Tooltip("probability:Q", format=".1%")],
        )
        text = base.mark_text(align="left", dx=5).encode(
            text=alt.Text("probability:Q", format=".1%")
        )
        st.altair_chart((bars + text).properties(height=150), width="stretch")
        st.caption(
            "Probabilities are model estimates, not certainty. The model only knows "
            "three species and will force any input into one of them."
        )


def explorer_tab(data: pd.DataFrame):
    st.subheader("Data explorer")
    chosen = st.multiselect("Filter by species", SPECIES, default=SPECIES)
    view = data[data["species"].isin(chosen)]
    if view.empty:
        st.info("Select at least one species.")
        return
    left, right = st.columns(2)
    x = left.selectbox("Horizontal feature", FEATURES, index=2, format_func=LABELS.get)
    y = right.selectbox("Vertical feature", FEATURES, index=3, format_func=LABELS.get)

    scatter = (
        alt.Chart(view)
        .mark_point(size=75, filled=True, opacity=0.75)
        .encode(
            x=alt.X(f"{x}:Q", title=LABELS[x], scale=alt.Scale(zero=False)),
            y=alt.Y(f"{y}:Q", title=LABELS[y], scale=alt.Scale(zero=False)),
            color=species_colour(),
            shape=alt.Shape("species:N", scale=alt.Scale(
                domain=SPECIES, range=["circle", "square", "triangle-up"])),
            tooltip=["species"] + FEATURES,
        )
        .properties(height=380)
        .interactive()
    )
    st.altair_chart(scatter, width="stretch")

    box = (
        alt.Chart(view)
        .mark_boxplot(size=32)
        .encode(
            x=alt.X("species:N", sort=SPECIES, title=None, axis=alt.Axis(labelAngle=0)),
            y=alt.Y(f"{x}:Q", title=LABELS[x], scale=alt.Scale(zero=False)),
            color=species_colour().legend(None),
        )
        .properties(height=300, title=f"{LABELS[x]} by species")
    )
    st.altair_chart(box, width="stretch")
    st.caption(f"Showing {len(view)} of {len(data)} flowers.")
    st.dataframe(view.rename(columns=LABELS), width="stretch", height=280)


def performance_tab(metrics: dict | None):
    st.subheader("Model performance")
    if metrics is None:
        st.warning(RUN_NOTEBOOK_MESSAGE)
        return
    if metrics.get("sklearn_version") != sklearn.__version__:
        st.warning(
            "These results were created with a different scikit-learn version. "
            "Run the notebook again to rebuild the model for your computer."
        )
    models = metrics["models"]
    best = metrics["best_model"]
    chosen = models[best]

    a, b, c = st.columns(3)
    a.metric("Selected model", best)
    b.metric("CV macro F1", f"{chosen['cv_f1_mean']:.3f}")
    c.metric("Test accuracy", f"{chosen['accuracy']:.1%}")

    st.markdown("#### Best model explanation")
    st.write(metrics["selection_reason"])

    names = {
        "cv_f1_mean": "CV macro F1 (mean)", "cv_f1_std": "CV std",
        "accuracy": "Test accuracy", "precision_macro": "Test precision",
        "recall_macro": "Test recall", "f1_macro": "Test macro F1",
    }
    table = pd.DataFrame(models).T[list(names)].astype(float).rename(columns=names)
    st.markdown("#### Model comparison")
    st.dataframe(table.style.format("{:.3f}"), width="stretch")

    long = table[["CV macro F1 (mean)", "Test macro F1"]].rename_axis("model").reset_index()
    long = long.melt("model", var_name="measure", value_name="score")
    chart = (
        alt.Chart(long)
        .mark_bar(cornerRadiusEnd=4)
        .encode(
            y=alt.Y("model:N", title=None, sort=list(models), axis=alt.Axis(labelLimit=200)),
            yOffset=alt.YOffset("measure:N"),
            x=alt.X("score:Q", scale=alt.Scale(domain=[0, 1]), title="Score"),
            color=alt.Color("measure:N", scale=alt.Scale(range=["#2f6b4f", "#b58b2a"]),
                            legend=alt.Legend(title=None, orient="top")),
            tooltip=["model", "measure", alt.Tooltip("score:Q", format=".3f")],
        )
        .properties(height=280)
    )
    st.altair_chart(chart, width="stretch")

    st.markdown("#### Confusion matrices (test set)")
    columns = st.columns(2)
    for index, (name, result) in enumerate(models.items()):
        columns[index % 2].altair_chart(
            confusion_chart(result["confusion_matrix"], name), width="stretch"
        )

    st.markdown("#### Feature importance (Random Forest, training data)")
    importance = pd.DataFrame(
        {"feature": [LABELS[f] for f in metrics["feature_importance"]],
         "importance": list(metrics["feature_importance"].values())}
    )
    bars = (
        alt.Chart(importance)
        .mark_bar(cornerRadiusEnd=4, color="#2f6b4f")
        .encode(
            y=alt.Y("feature:N", sort="-x", title=None),
            x=alt.X("importance:Q", title="Importance"),
            tooltip=["feature", alt.Tooltip("importance:Q", format=".3f")],
        )
        .properties(height=190)
    )
    st.altair_chart(bars, width="stretch")
    st.caption(
        "This describes the Random Forest, which may not be the selected model. "
        "Correlated features share importance."
    )


def about_tab():
    st.subheader("About")
    st.markdown(
        "**Intern:** Vaibhav Satish Zipare  \n"
        "**Internship:** Oasis Infobyte, Data Science track, Task 01  \n"
        "**Technologies:** Python, pandas, NumPy, scikit-learn, Matplotlib, seaborn, "
        "Altair, Streamlit, Joblib, pytest  \n"
        "**Repository:** https://github.com/vaibhavzipare/OIBSIP  \n"
        
    )
    st.markdown("#### Project limitations")
    st.markdown(
        "- Only 150 flowers, with a 30-flower test set, so scores are uncertain.\n"
        "- Only three species; any other flower is still assigned to one of them.\n"
        "- Measurements must be in centimetres and taken as in the original study.\n"
        "- This is a learning project, not a botanical identification tool."
    )


def main():
    st.set_page_config(page_title="Iris Flower Classification", page_icon="🌸", layout="wide")
    st.markdown(
        "<style>.block-container{max-width:1100px;padding-top:2.5rem}"
        "[data-testid='stMetric']{background:#eef2e8;border-radius:10px;padding:12px 16px}"
        "[data-testid='stMetricValue'],[data-testid='stMetricValue'] *{white-space:normal!important;overflow:visible!important;text-overflow:clip!important;font-size:1.6rem;line-height:1.3}"
        "h1,h2,h3{color:#1e4d38}</style>",
        unsafe_allow_html=True,
    )
    st.title("🌿 Iris Flower Classification")
    st.caption("Oasis Infobyte Data Science Internship · Task 01 · Vaibhav Satish Zipare")

    data = load_data()
    tabs = st.tabs(["Overview", "Flower Prediction", "Data Explorer", "Model Performance", "About"])
    with tabs[0]:
        overview_tab(data)
    with tabs[1]:
        prediction_tab(data)
    with tabs[2]:
        explorer_tab(data)
    with tabs[3]:
        performance_tab(load_metrics())
    with tabs[4]:
        about_tab()


if __name__ == "__main__":
    main()
