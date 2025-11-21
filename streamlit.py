# streamlit_banking_full.py
# Full, standalone Streamlit app for Banking Risk Weighting prediction + SHAP explainability.
# 
# FOR GOOGLE COLAB:
# This file will be created in Colab, then run using localtunnel or ngrok
#
# Requirements:
# pip install streamlit pandas numpy scikit-learn xgboost catboost imbalanced-learn shap joblib matplotlib seaborn

import os
import joblib
import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import shap
import warnings
warnings.filterwarnings("ignore")

from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.model_selection import train_test_split, RandomizedSearchCV
from sklearn.metrics import classification_report, accuracy_score
from sklearn.ensemble import RandomForestClassifier, VotingClassifier
from imblearn.combine import SMOTETomek
from xgboost import XGBClassifier
from catboost import CatBoostClassifier

# ------------------------------
# Config / paths - UPDATED FOR LOCAL USE
# ------------------------------
# Change these paths to match your local setup
DATA_PATH = "Banking_updated.csv"  # Place CSV in same folder as script
MODEL_PATH = "final_model.pkl"
SCALER_PATH = "scaler.pkl"

SHAP_BG_SAMPLE = 200   # background samples for SHAP (controls speed)

st.set_page_config(page_title="Banking Risk Predictor", layout="wide")
st.title("Banking Risk Weighting — Predictor & SHAP Explainability")

# ------------------------------
# Utility functions
# ------------------------------
@st.cache_data
def load_dataframe(path=DATA_PATH):
    if not os.path.exists(path):
        raise FileNotFoundError(f"Data file not found at: {path}")
    df = pd.read_csv(path)
    return df

@st.cache_data
def minimal_preprocess(df):
    """Label-encode object columns, create a few ratios if missing, fillna.
       Returns X (DataFrame), y (Series), and encoders dict for later use if needed.
    """
    df = df.copy()
    # Label encode text columns
    encoders = {}
    obj_cols = df.select_dtypes(include=["object"]).columns.tolist()
    for c in obj_cols:
        le = LabelEncoder()
        df[c] = le.fit_transform(df[c].astype(str))
        encoders[c] = le

    # safe create common ratios if missing
    def safe_create(col, num, den):
        if col not in df.columns and num in df.columns and den in df.columns:
            df[col] = df[num] / (df[den] + 1)

    safe_create("Loan_to_Income", "Bank Loans", "Estimated Income")
    safe_create("Deposit_to_Income", "Bank Deposits", "Estimated Income")
    safe_create("Savings_to_Income", "Saving Accounts", "Estimated Income")
    if "Liquidity_Ratio" not in df.columns and all(c in df.columns for c in ("Saving Accounts", "Checking Accounts", "Bank Loans")):
        df["Liquidity_Ratio"] = (df["Saving Accounts"] + df["Checking Accounts"]) / (df["Bank Loans"] + 1)

    # fill numeric NaNs with median
    df = df.fillna(df.median(numeric_only=True))

    if "Risk Weighting" not in df.columns:
        raise ValueError("Target column 'Risk Weighting' not found in dataset.")

    X = df.drop("Risk Weighting", axis=1)
    y = df["Risk Weighting"] - 1   # convert 1..5 -> 0..4

    return X, y, encoders

def train_selected_model(X_train_bal, y_train_bal, choice="xgb"):
    """Train a model. choice in {'xgb','rf','cat','ensemble'}"""
    if choice == "rf":
        model = RandomForestClassifier(n_estimators=200, max_depth=20, class_weight="balanced", random_state=42)
        model.fit(X_train_bal, y_train_bal)
        return model
    if choice == "cat":
        model = CatBoostClassifier(depth=10, iterations=300, learning_rate=0.05, verbose=0, random_state=42)
        model.fit(X_train_bal, y_train_bal)
        return model
    if choice == "ensemble":
        rf = RandomForestClassifier(n_estimators=200, max_depth=20, class_weight="balanced", random_state=42)
        xgb = XGBClassifier(n_estimators=300, learning_rate=0.05, max_depth=8,
                            subsample=0.9, colsample_bytree=0.9, eval_metric="mlogloss",
                            use_label_encoder=False, random_state=42)
        cat = CatBoostClassifier(depth=8, iterations=200, learning_rate=0.05, verbose=0, random_state=42)
        ensemble = VotingClassifier(estimators=[("rf", rf), ("xgb", xgb), ("cat", cat)], voting="soft")
        ensemble.fit(X_train_bal, y_train_bal)
        return ensemble
    # default xgb
    model = XGBClassifier(n_estimators=400, learning_rate=0.05, max_depth=8,
                          subsample=0.9, colsample_bytree=0.9, eval_metric="mlogloss",
                          use_label_encoder=False, random_state=42)
    model.fit(X_train_bal, y_train_bal)
    return model

def safe_predict_labels(model, X):
    """Return 1D integer label array from various model.predict outputs."""
    raw = model.predict(X)
    arr = np.asarray(raw)
    if arr.ndim == 1:
        return arr.astype(int)
    if arr.ndim == 2:
        # (n,1) -> flatten
        if arr.shape[1] == 1:
            return arr.reshape(-1).astype(int)
        # (n, n_classes) -> probabilities or one-hot -> argmax
        if arr.shape[0] == X.shape[0]:
            return arr.argmax(axis=1).astype(int)
        # fallback: try predict_proba
        try:
            proba = model.predict_proba(X)
            return np.asarray(proba).argmax(axis=1).astype(int)
        except Exception:
            return arr.reshape(-1).astype(int)
    raise ValueError(f"Unsupported prediction shape: {arr.shape}")

def build_shap_tree_explainer(model):
    """Return a TreeExplainer if possible, else None."""
    try:
        explainer = shap.TreeExplainer(model)
        return explainer
    except Exception:
        return None

# ------------------------------
# Load & preprocess data
# ------------------------------
try:
    df = load_dataframe(DATA_PATH)
except Exception as e:
    st.error(f"Could not load dataset at {DATA_PATH}: {e}")
    st.stop()

st.sidebar.markdown("**Dataset path:**")
st.sidebar.write(DATA_PATH)
st.write(f"Dataset rows: {df.shape[0]}, columns: {df.shape[1]}")
if st.checkbox("Show dataset preview"):
    st.dataframe(df.head(10))

# Preprocess
X, y, encoders = minimal_preprocess(df)

# Train/test split and scaling
scaler = None
if os.path.exists(SCALER_PATH):
    try:
        scaler = joblib.load(SCALER_PATH)
    except Exception:
        scaler = None

if scaler is None:
    scaler = StandardScaler()
    scaler.fit(X)
    joblib.dump(scaler, SCALER_PATH)

X_scaled = pd.DataFrame(scaler.transform(X), columns=X.columns)

X_train, X_test, y_train, y_test = train_test_split(X_scaled, y, test_size=0.2, random_state=42, stratify=y)

# Balance with SMOTE-Tomek
smt = SMOTETomek(random_state=42)
X_train_bal, y_train_bal = smt.fit_resample(X_train, y_train)

st.write("Class distribution (train before):", np.bincount(y_train))
st.write("Class distribution (train after SMOTE-Tomek):", np.bincount(y_train_bal))

# ------------------------------
# Model selection / loading / training
# ------------------------------
st.sidebar.markdown("---")
st.sidebar.header("Model options")
model_choice = st.sidebar.selectbox("Model to use / train", options=["xgb", "rf", "cat", "ensemble"], index=0)
use_saved_model = st.sidebar.checkbox("Load saved model from disk", value=True)
retrain_button = st.sidebar.button("Train / Retrain model now")

model = None
if use_saved_model and os.path.exists(MODEL_PATH):
    try:
        model = joblib.load(MODEL_PATH)
        st.sidebar.success("Loaded saved model from disk.")
    except Exception as e:
        st.sidebar.warning(f"Failed to load saved model: {e}")
        model = None

if retrain_button or model is None:
    with st.spinner("Training model (this may take a minute)..."):
        model = train_selected_model(X_train_bal, y_train_bal, choice=model_choice)
        # save model + scaler
        try:
            joblib.dump(model, MODEL_PATH)
            joblib.dump(scaler, SCALER_PATH)
            st.sidebar.success(f"Model & scaler saved to {MODEL_PATH} and {SCALER_PATH}")
        except Exception as e:
            st.sidebar.warning(f"Model trained but failed to save: {e}")

if model is None:
    st.error("No model available. Train a model or enable 'Load saved model'.")
    st.stop()

# ------------------------------
# Evaluation
# ------------------------------
preds = safe_predict_labels(model, X_test)
y_test_arr = np.asarray(y_test).reshape(-1).astype(int)
acc = (preds == y_test_arr).mean()
st.subheader("Model evaluation on held-out test set")
st.write(f"Test accuracy: **{acc:.3f}**")

report_dict = classification_report(y_test_arr, preds, output_dict=True)
report_df = pd.DataFrame(report_dict).transpose()
st.dataframe(report_df.style.format(precision=3))

# Confusion matrix display
from sklearn.metrics import ConfusionMatrixDisplay
fig_cm, ax_cm = plt.subplots(figsize=(6,5))
ConfusionMatrixDisplay.from_predictions(y_test_arr, preds, cmap="Blues", ax=ax_cm)
ax_cm.set_title("Confusion Matrix (test)")
st.pyplot(fig_cm)

# ------------------------------
# Feature importance
# ------------------------------
st.subheader("Global feature importance (XGBoost / Tree-based)")
try:
    if hasattr(model, "feature_importances_"):
        importances = model.feature_importances_
        feat_names = X.columns
    elif isinstance(model, VotingClassifier):
        # try xgb inside ensemble
        for name, est in model.named_estimators_.items():
            if hasattr(est, "feature_importances_"):
                importances = est.feature_importances_
                feat_names = X.columns
                break
        else:
            importances = None
    else:
        importances = None

    if importances is not None:
        idx = np.argsort(importances)[::-1]
        top_n = min(12, len(importances))
        fig_imp, ax_imp = plt.subplots(figsize=(8, max(3, top_n*0.3)))
        ax_imp.barh(np.array(feat_names)[idx[:top_n]][::-1], importances[idx[:top_n]][::-1])
        ax_imp.set_xlabel("Importance")
        ax_imp.set_title("Top features")
        st.pyplot(fig_imp)
    else:
        st.info("Feature importances not available for this model type.")
except Exception as e:
    st.warning(f"Could not compute feature importances: {e}")

# ------------------------------
# Per-sample prediction & SHAP explainability
# ------------------------------
st.subheader("Explain a single test customer (per-sample)")

sample_idx = st.number_input("Test sample index", min_value=0, max_value=len(X_test)-1, value=0, step=1)
if st.button("Show prediction & SHAP explanation for this sample"):
    sample = X_test.iloc[sample_idx:sample_idx+1]
    pred_scalar = int(np.asarray(model.predict(sample)).ravel()[0])
    pred_display = pred_scalar + 1
    st.write(f"Predicted Risk Weighting (1-5): **{pred_display}**")
    st.write("Customer feature values (scaled):")
    st.table(pd.DataFrame(sample.values, columns=X.columns))

    # Build TreeExplainer
    explainer = build_shap_tree_explainer(model)
    if explainer is None:
        st.warning("SHAP TreeExplainer not available for this model. Try XGBoost / RandomForest / Ensemble.")
    else:
        with st.spinner("Computing SHAP values (fast for single sample)..."):
            try:
                shap_vals = explainer.shap_values(sample)
                sv = np.asarray(shap_vals)

                # Extract per-feature SHAP vector for predicted class
                if isinstance(shap_vals, list):
                    class_shap_vec = np.asarray(shap_vals[pred_scalar][0])
                else:
                    if sv.ndim == 3:
                        if sv.shape[0] == 1 and sv.shape[1] == X.shape[1]:
                            class_shap_vec = sv[0, :, pred_scalar]
                        else:
                            perm_found = False
                            for perm in [(0,1,2),(0,2,1),(1,0,2),(1,2,0),(2,0,1),(2,1,0)]:
                                permuted = np.transpose(sv, axes=perm)
                                if permuted.shape[0] == 1 and permuted.shape[1] == X.shape[1]:
                                    class_shap_vec = permuted[0, :, pred_scalar]
                                    perm_found = True
                                    break
                            if not perm_found:
                                raise ValueError(f"Unhandled SHAP shape: {sv.shape}")
                    elif sv.ndim == 2:
                        class_shap_vec = sv[0, :]
                    else:
                        raise ValueError(f"Unhandled SHAP ndarray shape: {sv.shape}")

                # Validate length
                class_shap_vec = np.asarray(class_shap_vec).reshape(-1)
                if class_shap_vec.size != X.shape[1]:
                    raise ValueError(f"SHAP vector length {class_shap_vec.size} != n_features {X.shape[1]}")

                # Build contributions table
                feat_contrib = pd.DataFrame({
                    "feature": X.columns,
                    "feature_value": sample.values.flatten(),
                    "shap_value": class_shap_vec
                })
                feat_contrib["abs_shap"] = feat_contrib["shap_value"].abs()
                feat_contrib = feat_contrib.sort_values("abs_shap", ascending=False)

                # Plot top contributors
                topk = feat_contrib.head(10).iloc[::-1]
                fig, ax = plt.subplots(figsize=(8,5))
                ax.barh(topk["feature"], topk["shap_value"])
                ax.set_xlabel("SHAP value (contribution to predicted class)")
                ax.set_title(f"Top contributors (sample {sample_idx}, pred {pred_display})")
                st.pyplot(fig)

                # show table
                st.table(feat_contrib.head(10).reset_index(drop=True))

            except Exception as e:
                st.error(f"Failed to compute/extract SHAP values: {e}")

st.sidebar.markdown("---")
st.sidebar.markdown("**Recommendation:** XGBoost is recommended (fast inference + SHAP TreeExplainer support).")
st.caption(f"Data loaded from: {DATA_PATH}")