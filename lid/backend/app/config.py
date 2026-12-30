import os
from pathlib import Path


class Settings:
    def __init__(self) -> None:
        env_path = Path(__file__).resolve().parents[2] / '.env'
        if env_path.exists():
            from dotenv import load_dotenv

            load_dotenv(env_path)

        self.groq_api_key = os.getenv('GROQ_API_KEY', '').strip()
        self.gemini_api_key = os.getenv('GEMINI_API_KEY', '').strip()
        self.hf_api_token = os.getenv('HF_API_TOKEN', '').strip()
        self.groq_url = os.getenv('GROQ_URL', 'https://api.groq.com/v1/whisper').strip()
        self.hugging_face_url = os.getenv('HUGGING_FACE_URL', 'https://api-inference.huggingface.co/models/facebook/mms-lid-126').strip()


settings = Settings()
