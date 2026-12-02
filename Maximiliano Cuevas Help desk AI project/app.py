
import streamlit as st
import pandas as pd

from sklearn.pipeline import Pipeline
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression


st.set_page_config(
    page_title="PhishShield AI",
    page_icon="🛡️",
    layout="centered"
)


st.title("🛡️ PhishShield AI")
st.subheader("AI-Powered Message Classification")

st.write(
    "Analyze messages to identify potential phishing, "
    "spam, and legitimate communications."
)


# Load dataset and train AI model

@st.cache_resource
def train_model():

    data = pd.read_csv("tickets.csv")

    if not {"request", "category"}.issubset(data.columns):
        raise ValueError("Dataset columns are incorrect.")

    data = data.dropna(subset=["request", "category"])

    if len(data) < 3 or data["category"].nunique() < 2:
        raise ValueError("Not enough training data.")

    model = Pipeline([
        (
            "tfidf",
            TfidfVectorizer(
                lowercase=True,
                stop_words="english",
                ngram_range=(1, 2)
            )
        ),
        (
            "classifier",
            LogisticRegression(
                max_iter=1000,
                class_weight="balanced"
            )
        )
    ])

    model.fit(
        data["request"].astype(str),
        data["category"].astype(str)
    )

    return model, data


# Train model

try:
    model, data = train_model()
    st.success("AI Model Successfully Trained!")

except Exception as error:
    st.error(f"Training error: {error}")
    st.stop()


# Dataset information

st.divider()
st.header("Training Dataset")

col1, col2 = st.columns(2)

col1.metric("Training Examples", len(data))
col2.metric("Categories", data["category"].nunique())

with st.expander("View Training Dataset"):
    st.dataframe(data, use_container_width=True)


# Message input

st.divider()
st.header("Analyze a Message")

message = st.text_area(
    "Paste your email or message below:",
    height=160,
    placeholder="Enter a message to analyze..."
)


# Analyze message

if st.button("Analyze Message", type="primary"):

    if not message.strip():
        st.warning("Please enter a message.")

    else:

        prediction = model.predict([message])[0]

        probabilities = model.predict_proba([message])[0]

        confidence = max(probabilities) * 100

        st.divider()
        st.header("Analysis Results")

        if prediction == "Phishing":

            st.error("🚨 PHISHING DETECTED")

            st.write(
                "This message resembles phishing examples. "
                "Avoid suspicious links and requests for personal information."
            )

        elif prediction == "Spam":

            st.warning("📩 SPAM DETECTED")

            st.write(
                "This message resembles unwanted promotional messages."
            )

        else:

            st.success("✅ LEGITIMATE MESSAGE")

            st.write(
                "This message resembles legitimate examples. "
                "This does not guarantee that it is safe."
            )

        st.metric(
            "Model Confidence",
            f"{confidence:.2f}%"
        )

        st.caption(
            "Confidence is the model's predicted probability, "
            "not proof that the classification is correct."
        )

        # Display category probabilities

        st.subheader("Category Probabilities")

        results = pd.DataFrame({
            "Category": model.classes_,
            "Probability": probabilities * 100
        })

        results = results.sort_values(
            "Probability",
            ascending=False
        )

        for _, row in results.iterrows():

            st.write(
                f"{row['Category']}: "
                f"{row['Probability']:.2f}%"
            )

            st.progress(
                float(row["Probability"] / 100)
            )


# Explain the AI

st.divider()

st.header("How the AI Works")

st.write("""
**1. Input:** The user enters a message.

**2. Text Processing:** TF-IDF converts words into numerical features.

**3. AI Classification:** Logistic Regression identifies patterns
learned from the training dataset.

**4. Results:** The application displays the predicted category
and its confidence score.
""")

st.divider()

st.caption(
    "PhishShield AI is an educational prototype. "
    "It uses fictional training data and can make mistakes. "
    "Do not rely on it alone to determine whether a real message is safe."
)

st.caption("SkillsUSA Team Project | PhishShield AI")
