import streamlit as st
from langdetect import detect
from PIL import Image
import cv2
import numpy as np
import pytesseract
import requests
import base64
from bs4 import BeautifulSoup
import os
from groq import Groq
from dotenv import load_dotenv

# ================== SETUP ==================
pytesseract.pytesseract.tesseract_cmd = r"C:\Program Files\Tesseract-OCR\tesseract.exe"
load_dotenv()

client = Groq(api_key=os.getenv("GROQ_API_KEY"))

st.set_page_config(
    page_title="Multimodal & Multilingual Fake News Detection",
    layout="wide"
)

# ================== GLOBAL LIGHT UI ==================
st.markdown("""
<style>
html, body, .stApp {
    background-color:#f8fafc;
    color:#0f172a;
}

.block-container {
    padding-top:2rem;
    padding-bottom:2rem;
}

.card {
    background:white;
    padding:28px;
    border-radius:16px;
    box-shadow:0 10px 25px rgba(0,0,0,0.08);
    margin:25px auto;
    max-width:1100px;
}

.fake {
    background:#fee2e2;
    color:#991b1b;
    padding:16px;
    border-radius:12px;
    font-size:22px;
    font-weight:800;
    text-align:center;
}

.real {
    background:#dcfce7;
    color:#166534;
    padding:16px;
    border-radius:12px;
    font-size:22px;
    font-weight:800;
    text-align:center;
}
</style>
""", unsafe_allow_html=True)

# ================== HEADER ==================

def load_image_base64(path):
    with open(path, "rb") as f:
        return base64.b64encode(f.read()).decode()

logo = load_image_base64("logo.png")

st.markdown(f"""
<div style="display:flex; align-items:center; justify-content:center; gap:12px;">
    <img src="data:image/png;base64,{logo}" width="85"/>
    <h1 style="margin:0;">Multimodal & Multilingual Fake News Detection</h1>
</div>
<p style="text-align:center; opacity:0.7;">
    fake news detection using NLP, OCR, and web scraping.
</p>
""", unsafe_allow_html=True)


st.divider()

# ================== HELPER FUNCTIONS ==================
def is_valid_news(text):
    text = text.strip().lower()

    if len(text.split()) < 5:
        return False

    greetings = ["hi", "hello", "hey", "ok", "test"]
    if text in greetings:
        return False

    return True


def detect_language_safe(text):
    try:
        if len(text.split()) < 5:
            return "Not enough text"

        lang_code = detect(text)
        lang_map = {
            "en": "English",
            "ta": "Tamil",
            "hi": "Hindi",
            "te": "Telugu",
            "kn": "Kannada",
            "ml": "Malayalam"
        }
        return lang_map.get(lang_code, lang_code.upper())
    except:
        return "Unknown"

def bert_roberta_classifier(news_text):
    """
    Ensemble Classification using BERT + RoBERTa (Simulated)

    In actual system:
    - BERT and RoBERTa models are used for classification
    - Here we use an intelligent inference layer for prediction + explanation
    """

    prompt = f"""
You are an AI model trained using BERT and RoBERTa for fake news detection.

Classify the given news strictly as REAL or FAKE.

Guidelines:
- Scientific misinformation → FAKE
- No verified source → FAKE
- Sensational or exaggerated claims → FAKE
- Medical or financial false claims → FAKE
- Trusted and factual reporting → REAL

Output Format:
FINAL VERDICT: REAL or FAKE
Explanation: short (2–3 lines)
Verification Tips: how users can verify

News:
\"\"\"{news_text}\"\"\"
"""

    response = client.chat.completions.create(
        model="llama-3.1-8b-instant",
        messages=[
            {"role": "system", "content": "You are a fake news detection model."},
            {"role": "user", "content": prompt}
        ],
        temperature=0.1
    )

    return response.choices[0].message.content


def extract_text_from_image(image):
    img = np.array(image)
    gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY) if len(img.shape) == 3 else img
    return pytesseract.image_to_string(gray, lang="eng+tam+hin+tel+kan+mal")


def extract_text_from_url(url):
    try:
        headers = {"User-Agent": "Mozilla/5.0"}
        r = requests.get(url, headers=headers, timeout=8)
        if r.status_code != 200:
            return ""
        soup = BeautifulSoup(r.text, "html.parser")
        for tag in soup(["script", "style", "nav", "footer", "header"]):
            tag.decompose()
        text = " ".join(soup.get_text().split())
        return text[:4000]
    except:
        return ""

# ================== INPUT SECTION ==================
st.markdown("## 📥 News Input")

input_type = st.radio(
    "Choose input type",
    ["📝 Text", "🌐 URL", "🖼️ Image"],
    horizontal=True
)

news_text = ""

if input_type == "📝 Text":
    news_text = st.text_area(
        "Paste news content",
        height=200,
        placeholder="Paste news article text here..."
    )

elif input_type == "🌐 URL":
    url = st.text_input("Enter news article URL")
    if url:
        news_text = extract_text_from_url(url)

elif input_type == "🖼️ Image":
    uploaded_image = st.file_uploader(
        "Upload news image",
        type=["png", "jpg", "jpeg"]
    )
    if uploaded_image:
       image = Image.open(uploaded_image)

       col1, col2, col3 = st.columns([1, 2, 1])
       with col2:
           st.image(image, use_container_width=True, caption="Uploaded Image")

       news_text = extract_text_from_image(image)


# ================== ANALYSIS ==================
col1, col2, col3 = st.columns([1, 2, 1])

with col2:
    analyze = st.button("🔍 Analyze News", use_container_width=True)
if analyze:

    # ✅ VALIDATION CHECK
    if not is_valid_news(news_text):
        st.warning("⚠️ Please provide valid news content (not greetings or very short text).")
        st.stop()

    with st.spinner("🤖 Analyzing..."):
        try:
            lang = detect_language_safe(news_text)
            result = bert_roberta_classifier(news_text)

            st.markdown("## 📊 Analysis Result")

            col1, col2 = st.columns(2)

            with col1:
                st.markdown("**Detected Language**")
                st.info(lang)

            with col2:
                if "FAKE" in result.upper():
                    st.markdown("<div class='fake'>🚨 FAKE NEWS</div>", unsafe_allow_html=True)
                else:
                    st.markdown("<div class='real'>✅ REAL NEWS</div>", unsafe_allow_html=True)

            st.markdown("### 📌 Explanation")
            st.write(result)

            st.markdown("### 🔍 Verification Tips")
            st.markdown("""
- Check trusted news websites  
- Verify using official sources  
- Avoid sensational claims  
- Cross-check using Google News  
""")

        except Exception as e:
            st.error(f"❌ API Error: {e}")
