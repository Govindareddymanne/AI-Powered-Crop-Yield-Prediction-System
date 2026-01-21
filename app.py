import streamlit as st
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.preprocessing import LabelEncoder
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import r2_score, mean_absolute_error

# ---------------- STREAMLIT CONFIG ----------------
st.set_page_config(page_title="AI Crop Yield Prediction", layout="wide")
st.title("AI-Powered Crop Yield Prediction System")

# ---------------- LOAD DATA ----------------
@st.cache_data
def load_data():
    df = pd.read_csv("yield_df.csv")
    df.columns = df.columns.str.strip().str.lower()

    df.rename(columns={
        "area": "country",
        "item": "crop",
        "hg/ha_yield": "yield",
        "average_rain_fall_mm_per_year": "rainfall",
        "pesticides_tonnes": "pesticides",
        "avg_temp": "temperature"
    }, inplace=True)

    return df

df = load_data()

# ---------------- ENCODING ----------------
le_crop = LabelEncoder()
df["crop_enc"] = le_crop.fit_transform(df["crop"])

features = ["crop_enc", "rainfall", "temperature", "pesticides"]
target = "yield"

# ---------------- SIDEBAR ----------------
menu = st.sidebar.selectbox(
    "Select Module",
    ["Dataset Overview", "Train Model", "Predict Yield"]
)

# ================= DATASET OVERVIEW =================
if menu == "Dataset Overview":
    st.header("Dataset Overview")
    st.dataframe(df.head())
    st.write("Dataset Shape:", df.shape)
    st.subheader("Statistical Summary")
    st.dataframe(df.describe())

# ================= TRAIN MODEL =================
elif menu == "Train Model":
    st.header("Train Machine Learning Model")

    X = df[features]
    y = df[target]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    if st.button("Train Random Forest Model"):
        progress = st.progress(0)

        with st.spinner("Training model, please wait..."):
            progress.progress(10)

            model = RandomForestRegressor(
                n_estimators=150,
                random_state=42
            )
            progress.progress(30)

            model.fit(X_train, y_train)
            progress.progress(70)

            y_pred = model.predict(X_test)
            progress.progress(90)

            progress.progress(100)

        # Save results
        st.session_state["model"] = model
        st.session_state["y_test"] = y_test
        st.session_state["y_pred"] = y_pred

        st.success("Model training completed successfully")

        # ---- METRICS ----
        st.metric("R² Score", f"{r2_score(y_test, y_pred):.3f}")
        st.metric("Mean Absolute Error", f"{mean_absolute_error(y_test, y_pred):.2f}")

        cv_score = cross_val_score(model, X, y, cv=5, scoring="r2").mean()
        st.metric("Cross-Validated R²", f"{cv_score:.3f}")

# ================= PREDICTION =================
else:
    st.header("Predict Crop Yield")

    if "model" not in st.session_state:
        st.warning("Please train the model first")
    else:
        crop = st.selectbox("Crop", le_crop.classes_)
        rainfall = st.number_input("Rainfall (mm)", min_value=0.0)
        temperature = st.number_input("Temperature (°C)", min_value=0.0)
        pesticides = st.number_input("Pesticides Usage (tonnes)", min_value=0.0)

        if st.button("Predict Yield"):
            crop_enc = le_crop.transform([crop])[0]

            prediction = st.session_state["model"].predict(
                [[crop_enc, rainfall, temperature, pesticides]]
            )[0]

            st.success(f"🌾 Predicted Crop Yield: **{prediction:.2f} hg/ha**")

            # ================= VISUALIZATIONS AT LAST =================
            st.divider()
            st.subheader("Prediction Visualizations")

            # 1️⃣ Prediction vs Historical Yield
            fig, ax = plt.subplots()
            ax.hist(df["yield"], bins=30, alpha=0.6, label="Historical Yield")
            ax.axvline(prediction, color="red", linewidth=2, label="Predicted Yield")
            ax.set_xlabel("Yield")
            ax.set_ylabel("Frequency")
            ax.legend()
            st.pyplot(fig)

            # 2️⃣ Actual vs Predicted
            fig, ax = plt.subplots()
            ax.scatter(
                st.session_state["y_test"],
                st.session_state["y_pred"],
                alpha=0.6
            )
            ax.plot(
                [st.session_state["y_test"].min(), st.session_state["y_test"].max()],
                [st.session_state["y_test"].min(), st.session_state["y_test"].max()],
                "r--"
            )
            ax.set_xlabel("Actual Yield")
            ax.set_ylabel("Predicted Yield")
            st.pyplot(fig)

            # 3️⃣ Residual Error Distribution
            residuals = st.session_state["y_test"] - st.session_state["y_pred"]
            fig, ax = plt.subplots()
            sns.histplot(residuals, kde=True, ax=ax)
            ax.set_xlabel("Prediction Error")
            st.pyplot(fig)

            # 4️⃣ Feature Importance
            fig, ax = plt.subplots()
            pd.Series(
                st.session_state["model"].feature_importances_,
                index=features
            ).sort_values().plot(kind="barh", ax=ax)
            st.pyplot(fig)

            # 5️⃣ Heatmap
            st.subheader("Feature Correlation Heatmap")
            fig, ax = plt.subplots()
            sns.heatmap(
                df[["rainfall", "temperature", "pesticides", "yield"]].corr(),
                annot=True,
                cmap="coolwarm",
                ax=ax
            )
            st.pyplot(fig)
