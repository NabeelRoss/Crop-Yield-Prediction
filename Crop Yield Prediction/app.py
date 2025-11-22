import os
import io
import pickle
import numpy as np
import pandas as pd
import streamlit as st
from typing import List, Tuple

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

# -------------------------------
# Streamlit Page Configuration
# -------------------------------
st.set_page_config(
    page_title="Crop Yield Predictor",
    page_icon="🌾",
    layout="wide",
    initial_sidebar_state="expanded",
)

# -------------------------------
# Helper Functions
# -------------------------------

def validate_columns(df: pd.DataFrame) -> Tuple[bool, List[str]]:
    """Check if required columns exist. Return (ok, missing_cols)."""
    required = [
        "Crop", "Crop_Year", "Season", "State",
        "Area", "Production", "Annual_Rainfall",
        "Fertilizer", "Pesticide", "Yield",
    ]
    missing = [c for c in required if c not in df.columns]
    return (len(missing) == 0, missing)


def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """Create additional features and drop leakage columns."""
    df = df.copy()

    # Remove obviously impossible/invalid rows
    for col in ["Area", "Annual_Rainfall", "Fertilizer", "Pesticide", "Production", "Yield"]:
        if col in df.columns:
            df = df[~df[col].isin([np.inf, -np.inf])]

    # Handle zero or negative area to avoid division issues
    df = df[df["Area"] > 0]

    # Fertilizer & pesticide per hectare
    df["Fertilizer_per_ha"] = df["Fertilizer"] / df["Area"]
    df["Pesticide_per_ha"] = df["Pesticide"] / df["Area"]

    # Time feature
    base_year = int(df["Crop_Year"].min()) if "Crop_Year" in df.columns else 1997
    df["Years_Since_Base"] = df["Crop_Year"] - base_year

    # Drop leakage column: Production directly defines Yield
    if "Production" in df.columns:
        df = df.drop(columns=["Production"])  # avoid leakage with Yield

    # Optional: drop raw totals now that per-ha created (keeps Area though)
    df = df.drop(columns=["Fertilizer", "Pesticide"], errors="ignore")

    return df


def get_feature_sets(df: pd.DataFrame) -> Tuple[List[str], List[str]]:
    cat_cols = [c for c in ["Crop", "Season", "State"] if c in df.columns]
    num_cols = [c for c in [
        "Crop_Year", "Years_Since_Base", "Area", "Annual_Rainfall",
        "Fertilizer_per_ha", "Pesticide_per_ha"
    ] if c in df.columns]
    return cat_cols, num_cols


def make_pipeline(cat_cols: List[str], num_cols: List[str]):
    preprocessor = ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), num_cols),
            ("cat", OneHotEncoder(handle_unknown="ignore"), cat_cols),
        ]
    )

    model = RandomForestRegressor(n_estimators=400, random_state=42, n_jobs=-1)

    pipe = Pipeline(
        steps=[
            ("prep", preprocessor),
            ("model", model),
        ]
    )
    return pipe


def evaluate(y_true, y_pred) -> pd.DataFrame:
    mae = mean_absolute_error(y_true, y_pred)
    rmse = mean_squared_error(y_true, y_pred, squared=False)
    r2 = r2_score(y_true, y_pred)
    return pd.DataFrame({
        "MAE": [mae],
        "RMSE": [rmse],
        "R2": [r2]
    })


def extract_feature_importance(fitted_pipe: Pipeline, cat_cols: List[str], num_cols: List[str]) -> pd.DataFrame:
    """Map model.feature_importances_ to readable column names after OHE."""
    model = fitted_pipe.named_steps["model"]
    prep = fitted_pipe.named_steps["prep"]

    # Get transformed feature names
    ohe = prep.named_transformers_["cat"]
    num_names = num_cols
    cat_names = list(ohe.get_feature_names_out(cat_cols)) if cat_cols else []
    feature_names = num_names + cat_names

    if not hasattr(model, "feature_importances_"):
        return pd.DataFrame()

    importances = model.feature_importances_
    return (
        pd.DataFrame({"feature": feature_names, "importance": importances})
        .sort_values("importance", ascending=False)
        .reset_index(drop=True)
    )


def make_prediction_df(
    crop: str,
    season: str,
    state: str,
    crop_year: int,
    area: float,
    annual_rainfall: float,
    fertilizer: float,
    pesticide: float,
    base_year: int,
) -> pd.DataFrame:
    data = {
        "Crop": [crop],
        "Season": [season],
        "State": [state],
        "Crop_Year": [crop_year],
        "Area": [area],
        "Annual_Rainfall": [annual_rainfall],
        "Fertilizer_per_ha": [fertilizer / area if area > 0 else 0.0],
        "Pesticide_per_ha": [pesticide / area if area > 0 else 0.0],
        "Years_Since_Base": [crop_year - base_year],
    }
    return pd.DataFrame(data)


# -------------------------------
# Sidebar — Data Loading
# -------------------------------
st.sidebar.title("📥 Load Data")
uploaded = st.sidebar.file_uploader(
    "Upload your dataset CSV (with the specified columns)", type=["csv"]
)

sample_hint = (
    "Required columns: Crop, Crop_Year, Season, State, Area, Production, "
    "Annual_Rainfall, Fertilizer, Pesticide, Yield"
)

if uploaded is None:
    st.sidebar.info("No file uploaded yet. " + sample_hint)

# -------------------------------
# Main Header
# -------------------------------
st.title("🌾 Crop Yield Predictor")
st.caption("Train a regression model to predict Yield (tons/ha) from Indian agriculture data (1997–2020)")

# -------------------------------
# Load and validate
# -------------------------------
if uploaded is not None:
    df = pd.read_csv(uploaded)
    ok, missing = validate_columns(df)
    if not ok:
        st.error(f"Missing required columns: {missing}")
        st.stop()

    st.subheader("👀 Preview")
    st.dataframe(df.head(20), use_container_width=True)

    with st.expander("Basic Info", expanded=False):
        c1, c2, c3 = st.columns(3)
        c1.metric("Rows", f"{len(df):,}")
        c2.metric("Columns", f"{len(df.columns):,}")
        c3.write("\n")
        c3.success("Dataset looks good! ")
        st.write("Columns:", list(df.columns))

    # ---------------------------
    # EDA (quick visuals)
    # ---------------------------
    st.subheader("📊 Quick EDA")
    eda_col1, eda_col2 = st.columns(2)
    with eda_col1:
        st.write("Top 10 Crops by records")
        st.bar_chart(df["Crop"].value_counts().head(10))
    with eda_col2:
        st.write("Top 10 States by records")
        st.bar_chart(df["State"].value_counts().head(10))

    with st.expander("Yield over years (median)"):
        if "Crop_Year" in df.columns:
            by_year = df.groupby("Crop_Year")["Yield"].median().reset_index()
            st.line_chart(by_year.set_index("Crop_Year"))

    # ---------------------------
    # Feature Engineering
    # ---------------------------
    st.subheader("🧪 Feature Engineering")
    df_fe = engineer_features(df)
    st.write("Engineered columns added: `Fertilizer_per_ha`, `Pesticide_per_ha`, `Years_Since_Base`.")

    # ---------------------------
    # Train / Test Split
    # ---------------------------
    target_col = "Yield"
    X = df_fe.drop(columns=[target_col])
    y = df_fe[target_col]

    cat_cols, num_cols = get_feature_sets(df_fe)

    test_size = st.slider("Test size (validation split)", 0.1, 0.4, 0.2, 0.05)
    random_state = st.number_input("Random state", value=42, step=1)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=int(random_state)
    )

    # ---------------------------
    # Model
    # ---------------------------
    st.subheader("🤖 Train Model")
    pipe = make_pipeline(cat_cols, num_cols)

    with st.spinner("Training model..."):
        pipe.fit(X_train, y_train)
    st.success("Model trained successfully!")

    # ---------------------------
    # Evaluation
    # ---------------------------
    y_pred = pipe.predict(X_test)
    metrics_df = evaluate(y_test, y_pred)

    m1, m2, m3 = st.columns(3)
    m1.metric("MAE", f"{metrics_df['MAE'].iloc[0]:.4f}")
    m2.metric("RMSE", f"{metrics_df['RMSE'].iloc[0]:.4f}")
    m3.metric("R²", f"{metrics_df['R2'].iloc[0]:.4f}")

    with st.expander("Show metrics table"):
        st.dataframe(metrics_df, use_container_width=True)

    # ---------------------------
    # Feature Importance
    # ---------------------------
    st.subheader("🔎 Feature Importance (Random Forest)")
    imp_df = extract_feature_importance(pipe, cat_cols, num_cols)
    if not imp_df.empty:
        st.dataframe(imp_df, use_container_width=True)
        st.bar_chart(imp_df.set_index("feature")["importance"].head(25))
    else:
        st.info("This model does not expose feature importances.")

    # ---------------------------
    # Prediction Playground
    # ---------------------------
    st.subheader("🧮 Try a Prediction")

    # Use unique values from training data for select boxes
    base_year = int(df["Crop_Year"].min())

    pcol1, pcol2, pcol3 = st.columns(3)
    with pcol1:
        crop = st.selectbox("Crop", sorted(df["Crop"].dropna().unique().tolist()))
    with pcol2:
        season = st.selectbox("Season", sorted(df["Season"].dropna().unique().tolist()))
    with pcol3:
        state = st.selectbox("State", sorted(df["State"].dropna().unique().tolist()))

    pcol4, pcol5, pcol6 = st.columns(3)
    with pcol4:
        crop_year = st.number_input("Crop Year", value=int(df["Crop_Year"].median()), step=1)
    with pcol5:
        area = st.number_input("Area (hectares)", value=float(max(1.0, df["Area"].median() if pd.notnull(df["Area"].median()) else 1.0)))
    with pcol6:
        rainfall = st.number_input("Annual Rainfall (mm)", value=float(df["Annual_Rainfall"].median()))

    pcol7, pcol8 = st.columns(2)
    with pcol7:
        fertilizer_total = st.number_input("Fertilizer used (kg)", value=float(max(0.0, df["Fertilizer"].median())))
    with pcol8:
        pesticide_total = st.number_input("Pesticide used (kg)", value=float(max(0.0, df["Pesticide"].median())))

    if st.button("Predict Yield"):
        pred_df = make_prediction_df(
            crop, season, state, int(crop_year), float(area), float(rainfall),
            float(fertilizer_total), float(pesticide_total), base_year
        )
        pred = pipe.predict(pred_df)[0]
        st.success(f"Predicted Yield: **{pred:.4f}** (tons/ha)")

    # ---------------------------
    # Download trained model
    # ---------------------------
    st.subheader("💾 Export Model")
    buffer = io.BytesIO()
    pickle.dump({
        "pipeline": pipe,
        "cat_cols": cat_cols,
        "num_cols": num_cols,
        "base_year": base_year,
    }, buffer)
    buffer.seek(0)

    st.download_button(
        label="Download trained model (.pkl)",
        data=buffer,
        file_name="crop_yield_pipeline.pkl",
        mime="application/octet-stream",
    )

else:
    st.info("👈 Upload your CSV to begin. " + sample_hint)

st.markdown("---")
st.caption("Built with Streamlit • RandomForest + OneHotEncoder • Avoids leakage from Production")
