import streamlit as st
import seaborn as sns
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report

st.set_page_config(
    page_title="Titanic Survival Predictor",
    page_icon="🚢",
    layout="wide"
)

@st.cache_resource
def train_model():
    # Seaborn downloads/caches this dataset the first time it is requested.
    data = sns.load_dataset("titanic")

    numeric_features = ["age", "sibsp", "parch", "fare"]
    categorical_features = ["pclass", "sex", "embarked", "alone"]
    features = numeric_features + categorical_features

    X = data[features].copy()
    y = data["survived"].astype(int)

    numeric_pipeline = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler())
    ])
    categorical_pipeline = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore"))
    ])

    preprocessor = ColumnTransformer(transformers=[
        ("numeric", numeric_pipeline, numeric_features),
        ("categorical", categorical_pipeline, categorical_features)
    ])

    pipeline = Pipeline(steps=[
        ("preprocessor", preprocessor),
        ("classifier", LogisticRegression(max_iter=1000))
    ])

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    pipeline.fit(X_train, y_train)
    y_pred = pipeline.predict(X_test)

    metrics = {
        "accuracy": accuracy_score(y_test, y_pred),
        "confusion_matrix": confusion_matrix(y_test, y_pred),
        "report": classification_report(
            y_test, y_pred, output_dict=True, zero_division=0
        ),
        "rows": len(data)
    }
    return pipeline, metrics

st.title("🚢 Titanic Survival Predictor")
st.markdown("### A little history, a little machine learning.")
st.write("Enter passenger details to estimate the likelihood of survival.")

try:
    with st.spinner("Preparing the Titanic dataset and training Logistic Regression..."):
        model, metrics = train_model()
except Exception as e:
    st.error("The Titanic dataset could not be loaded or the model could not be trained.")
    st.info("This app loads the dataset using Seaborn, so an internet connection may be needed the first time it runs.")
    st.exception(e)
    st.stop()

# Bright, simple palette: coral, sunshine yellow and teal.
st.markdown(
    """
    <div style="background: linear-gradient(100deg, #FF6B6B, #FFD166, #2EC4B6);
                padding: 16px 22px; border-radius: 16px; color: #243047;
                font-weight: 700; margin-bottom: 18px;">
        ✨ Passenger survival estimate · Logistic Regression
    </div>
    """,
    unsafe_allow_html=True
)

left, right = st.columns([1.15, 0.85], gap="large")

with left:
    st.subheader("🧳 Passenger information")
    with st.form("passenger_form"):
        col1, col2 = st.columns(2)
        with col1:
            pclass = st.selectbox("Ticket class", [1, 2, 3], index=2,
                                  format_func=lambda x: {1:"1st class", 2:"2nd class", 3:"3rd class"}[x])
            sex = st.selectbox("Sex", ["female", "male"])
            age = st.slider("Age", 0, 80, 25)
            sibsp = st.number_input("Siblings / spouses aboard", 0, 8, 0)
        with col2:
            parch = st.number_input("Parents / children aboard", 0, 6, 0)
            fare = st.number_input("Ticket fare", min_value=0.0, max_value=600.0,
                                   value=32.0, step=1.0)
            embarked = st.selectbox("Port of embarkation", ["S", "C", "Q"],
                                    format_func=lambda x: {"S":"Southampton", "C":"Cherbourg", "Q":"Queenstown"}[x])
            alone = st.selectbox("Travelling alone?", [False, True],
                                 format_func=lambda x: "Yes" if x else "No")
        submitted = st.form_submit_button("✨ Predict survival", use_container_width=True, type="primary")

with right:
    st.subheader("📊 Model snapshot")
    st.metric("Test accuracy", f"{metrics['accuracy']:.1%}")
    st.metric("Passengers in dataset", f"{metrics['rows']:,}")
    st.caption("Accuracy is measured on a held-out test set.")
    with st.expander("See classification report"):
        report = metrics["report"]
        report_df = pd.DataFrame({
            "Class": ["Did not survive", "Survived"],
            "Precision": [report["0"]["precision"], report["1"]["precision"]],
            "Recall": [report["0"]["recall"], report["1"]["recall"]],
            "F1-score": [report["0"]["f1-score"], report["1"]["f1-score"]]
        })
        st.dataframe(report_df, hide_index=True, use_container_width=True)
    with st.expander("Confusion matrix"):
        cm = pd.DataFrame(
            metrics["confusion_matrix"],
            index=["Actual: No", "Actual: Yes"],
            columns=["Predicted: No", "Predicted: Yes"]
        )
        st.dataframe(cm, use_container_width=True)

if submitted:
    passenger = pd.DataFrame([{
        "pclass": pclass,
        "sex": sex,
        "age": age,
        "sibsp": sibsp,
        "parch": parch,
        "fare": fare,
        "embarked": embarked,
        "alone": alone
    }])

    prediction = int(model.predict(passenger)[0])
    probability = float(model.predict_proba(passenger)[0][1])

    st.divider()
    st.subheader("🎯 Prediction result")
    result_col, probability_col = st.columns(2)
    with result_col:
        if prediction == 1:
            st.success("The model predicts: SURVIVED")
        else:
            st.warning("The model predicts: DID NOT SURVIVE")
    with probability_col:
        st.metric("Estimated survival probability", f"{probability:.1%}")
        st.progress(probability)


st.divider()
