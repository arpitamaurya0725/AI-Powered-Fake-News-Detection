
import streamlit as st
import joblib
import re
from pathlib import Path

# ---------------- PAGE SETTINGS ----------------
st.set_page_config(
    page_title="AI News Credibility Analyzer",
    page_icon="🔎",
    layout="wide",
    initial_sidebar_state="expanded"
)

MODEL_PATH = Path("model/fake_news_model.pkl")
VECTORIZER_PATH = Path("model/tfidf_vectorizer.pkl")

# ---------------- CUSTOM DESIGN ----------------
st.markdown("""
<style>
.main .block-container {
    max-width: 1100px;
    padding-top: 2rem;
    padding-bottom: 3rem;
}
.hero {
    padding: 25px;
    border-radius: 16px;
    background: linear-gradient(120deg, #172554, #1d4ed8);
    color: white;
    margin-bottom: 20px;
}
.hero h1 { color: white; margin-bottom: 8px; }
.hero p { color: #e0e7ff; font-size: 16px; }
.result-card {
    padding: 20px;
    border-radius: 12px;
    border: 1px solid #d1d5db;
    margin: 12px 0;
}
.small-note { font-size: 13px; color: #64748b; }
</style>
""", unsafe_allow_html=True)

# ---------------- MODEL LOADING ----------------
@st.cache_resource
def load_model():
    model = joblib.load(MODEL_PATH)
    vectorizer = joblib.load(VECTORIZER_PATH)
    return model, vectorizer

def clean_text(text):
    text = str(text).lower()
    text = re.sub(r"http\S+|www\S+", " ", text)
    text = re.sub(r"[^a-z\s]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text

# ---------------- SIDEBAR ----------------
with st.sidebar:
    st.title("🔎 News Analyzer")
    st.caption("BCA Machine Learning Project")
    st.divider()

    st.subheader("How it works")
    st.write("1. Enter an English news article.")
    st.write("2. Text is cleaned and converted into TF-IDF features.")
    st.write("3. Logistic Regression predicts Fake or Real.")
    st.write("4. The app displays the prediction and model confidence.")

    st.divider()
    st.subheader("Technology Stack")
    st.write("• Python")
    st.write("• Pandas")
    st.write("• Scikit-learn")
    st.write("• TF-IDF Vectorizer")
    st.write("• Logistic Regression")
    st.write("• Streamlit")

    st.divider()
    st.caption(
        "This application classifies text using a trained dataset. "
        "It does not independently verify facts on the internet."
    )

# ---------------- MAIN PAGE ----------------
st.markdown("""
<div class="hero">
    <h1>AI-Powered Fake News Detection</h1>
    <p>Analyze news text using Natural Language Processing
    and Machine Learning.</p>
</div>
""", unsafe_allow_html=True)

st.write(
    "Enter a news headline and, preferably, the complete article "
    "to receive a model-based classification."
)

news = st.text_area(
    "📰 Paste News Headline and Article",
    height=230,
    placeholder="Paste the headline and full news article here..."
)

col1, col2 = st.columns([1, 1])

with col1:
    analyze = st.button(
        "🔍 Analyze News",
        type="primary",
        use_container_width=True
    )

with col2:
    clear = st.button(
        "Clear Input",
        use_container_width=True
    )

if clear:
    st.rerun()

# ---------------- ANALYSIS ----------------
if analyze:
    if len(news.strip()) < 20:
        st.warning("Please enter at least 20 characters of news text.")

    else:
        cleaned = clean_text(news)

        if len(cleaned) < 10:
            st.warning("Please enter valid English news text.")

        elif not MODEL_PATH.exists() or not VECTORIZER_PATH.exists():
            st.error(
                "Model files are missing. Please run train_model.py first."
            )

        else:
            try:
                with st.spinner("Analyzing news text..."):
                    model, vectorizer = load_model()
                    features = vectorizer.transform([cleaned])
                    prediction = int(model.predict(features)[0])
                    probabilities = model.predict_proba(features)[0]

                fake_probability = float(probabilities[0]) * 100
                real_probability = float(probabilities[1]) * 100
                confidence = max(fake_probability, real_probability)

                st.divider()
                st.header("📊 Analysis Results")

                if confidence < 65:
                    st.warning("⚠️ Prediction: Uncertain — Please Verify")
                    st.write(
                        "The model is not sufficiently confident in "
                        "its classification. Review the news using "
                        "reliable sources."
                    )
                elif prediction == 0:
                    st.error("🚨 Prediction: Fake News")
                    st.write(
                        "The model classified this text as Fake News "
                        "based on patterns learned during training."
                    )
                else:
                    st.success("✅ Prediction: Real News")
                    st.write(
                        "The model classified this text as Real News "
                        "based on patterns learned during training."
                    )

                metric1, metric2 = st.columns(2)

                with metric1:
                    st.metric("Model Confidence", f"{confidence:.2f}%")
                    st.progress(int(round(confidence)))

                with metric2:
                    st.metric("Words Analyzed", len(cleaned.split()))
                    st.metric("Characters Entered", len(news.strip()))

                st.subheader("Class Probability Scores")

                p1, p2 = st.columns(2)
                with p1:
                    st.write("**Fake News probability**")
                    st.progress(int(round(fake_probability)))
                    st.write(f"{fake_probability:.2f}%")

                with p2:
                    st.write("**Real News probability**")
                    st.progress(int(round(real_probability)))
                    st.write(f"{real_probability:.2f}%")

                with st.expander("How should I interpret this result?"):
                    st.write(
                        "The model compares the input text with language "
                        "patterns learned from its training dataset. "
                        "Confidence represents the model's predicted "
                        "probability, not the verified truth of the claim."
                    )
                    st.write(
                        "A longer article may provide more useful text "
                        "features than a short headline. However, more "
                        "text does not guarantee a correct prediction."
                    )

                st.info(
                    "Important limitation: This application does not "
                    "check live news websites or independently verify "
                    "claims. Confirm important information using multiple "
                    "reliable sources and professional fact-checkers."
                )

            except Exception as error:
                st.error("Unable to analyze the news.")
                st.caption(f"Technical details: {error}")

# ---------------- FOOTER ----------------
st.divider()
st.caption(
    "AI-Powered Fake News Detection & Credibility Analysis System | "
    "BCA Project | NLP + Machine Learning"
)
