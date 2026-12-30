import streamlit as st
import requests

# Page setup
st.set_page_config(page_title="SA Language Detector", page_icon="🇿🇦", layout="centered")
st.title("🇿🇦 South African Language Detector")
st.write("Upload audio or record live — Supports Zulu, Xhosa, Sesotho, Afrikaans, & English!")

# Hugging Face Config
HF_TOKEN = ""
API_URL = "https://api-inference.huggingface.co/models/facebook/mms-lid-126"
HEADERS = {"Authorization": f"Bearer {HF_TOKEN}"}
SUPPORTED_AUDIO_TYPES = ["mp3", "wav", "m4a", "ogg", "flac", "webm"]

# Pure 5 South African Languages ka exact mapping
lang_mapping = {
    "zul": "isiZulu 🇿🇦",
    "xho": "isiXhosa 🇿🇦",
    "sot": "Sesotho 🇿🇦",
    "afr": "Afrikaans 🇿🇦",
    "eng": "English 🇬🇧/🇿🇦"
}


def detect_language(audio_bytes: bytes, filename: str = "audio.wav", content_type: str = "audio/wav"):
    try:
        files = {
            "audio": (filename, audio_bytes, content_type)
        }
        response = requests.post("http://localhost:8000/detect/upload", files=files, timeout=30)
        response.raise_for_status()
        data = response.json()

        language_name = data.get("language")
        confidence = data.get("confidence")
        if not language_name:
            return None, None, "Backend ne koi language return nahi ki."

        return language_name, confidence, None

    except requests.exceptions.RequestException as e:
        return None, None, f"Error connecting to local backend: {e}"
    except Exception as e:
        return None, None, f"Unexpected error: {e}"


# UI Tabs for Input
tab1, tab2 = st.tabs(["📁 Upload Audio File", "🎙️ Record Live Voice"])
audio_data = None
filename = "audio.wav"
content_type = "audio/wav"

with tab1:
    uploaded_file = st.file_uploader(
        "Choose audio file (.mp3, .wav, .m4a, .ogg, .flac, .webm)",
        type=SUPPORTED_AUDIO_TYPES,
    )
    if uploaded_file is not None:
        audio_data = uploaded_file.read()
        filename = uploaded_file.name or "audio.wav"
        content_type = uploaded_file.type or "audio/wav"
        st.audio(audio_data, format=content_type)

with tab2:
    st.write("Click the mic below to record your voice:")
    recorded_audio = st.audio_input("Record a voice message")
    if recorded_audio is not None:
        audio_data = recorded_audio.read()
        filename = "recording.webm"
        content_type = recorded_audio.type if hasattr(recorded_audio, "type") else "audio/webm"
        st.audio(audio_data, format=content_type)

if audio_data is not None:
    with st.spinner("Detecting language automatically..."):
        language_name, confidence, error = detect_language(audio_data, filename, content_type)

    if error:
        st.error(error)
    else:
        st.success(f"### 🎉 Result: {language_name}")
        st.info(f"**Confidence Score:** {confidence:.2f}%")
