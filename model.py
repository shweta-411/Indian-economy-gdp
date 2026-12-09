from pathlib import Path

import joblib
import pandas as pd
import streamlit as st


PROJECT_DIR = Path(__file__).resolve().parent
MODEL_PATH = PROJECT_DIR / "economyr.pkl"
DATA_PATH = PROJECT_DIR / "india_macro_worldbank.csv"

st.set_page_config(page_title="India GDP Predictor", page_icon="📈", layout="wide")


@st.cache_resource
def load_model():
    return joblib.load(MODEL_PATH)


@st.cache_data
def load_history():
    return pd.read_csv(DATA_PATH)


model = load_model()
history = load_history()
first_year = int(history["year"].min())
last_year = int(history["year"].max())

st.title("India GDP Predictor")
st.write(
    "Explore historical GDP and estimate GDP for a selected year using the "
    "project's linear regression model."
)

with st.sidebar:
    st.header("Prediction")
    selected_year = st.number_input(
        "Year",
        min_value=first_year,
        max_value=2100,
        value=max(last_year + 3, 2027),
        step=1,
    )

selected_year = int(selected_year)
prediction = float(model.predict(pd.DataFrame({"year": [selected_year]}))[0][0])
latest_gdp = float(history.loc[history["year"] == last_year, "gdp_usd"].iloc[0])

estimate_label = "GDP forecast" if selected_year > last_year else "Model estimate"
estimate_column, latest_column = st.columns(2)
with estimate_column:
    st.metric(estimate_label, f"${prediction / 1e12:,.2f}T")
    st.caption(f"Estimated value: ${prediction:,.0f} USD")
with latest_column:
    st.metric(f"Latest observed GDP ({last_year})", f"${latest_gdp / 1e12:,.2f}T")

if selected_year > last_year:
    st.info(
        f"The selected year is beyond the latest observed data ({last_year}). "
        "This is a linear-model extrapolation, not an official economic forecast."
    )

st.subheader("Historical GDP and model estimate")
chart_history = history[["year", "gdp_usd"]].copy()
chart_history["Historical GDP (USD trillions)"] = chart_history.pop("gdp_usd") / 1e12

model_years = pd.DataFrame({"year": range(first_year, selected_year + 1)})
model_years["Model estimate (USD trillions)"] = (
    model.predict(model_years[["year"]]).ravel() / 1e12
)

chart_data = (
    chart_history[["year", "Historical GDP (USD trillions)"]]
    .merge(model_years, on="year", how="outer")
    .sort_values("year")
    .set_index("year")
)
st.line_chart(chart_data)
st.caption(
    f"Historical values are from the project dataset ({first_year}–{last_year}). "
    "The model line shows the fitted linear trend and its extension to the selected year."
)