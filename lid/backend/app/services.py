import io
import time
import httpx
import logging
import concurrent.futures
from .config import settings
from .utils import map_language, format_duration, get_mime_type
from .schemas import DetectionResult
from .local_classifier import get_detector

logger = logging.getLogger(__name__)

GROQ_TRANSCRIPTION_URL = 'https://api.groq.com/openai/v1/audio/transcriptions'
GROQ_CHAT_URL = 'https://api.groq.com/openai/v1/chat/completions'
GEMINI_URL = 'https://generativelanguage.googleapis.com/v1beta/models/gemini-2.0-flash:generateContent'

SUPPORTED_LANGUAGES = ['English', 'Afrikaans', 'Zulu', 'Xhosa', 'Sesotho']


def transcribe_with_whisper(audio_bytes: bytes, filename: str, language_hint: str = '') -> str:
    """Use Groq Whisper for transcription only — optionally pass detected language."""
    headers = {'Authorization': f'Bearer {settings.groq_api_key}'}
    mime = get_mime_type(filename)

    files = {
        'file': (filename, audio_bytes, mime),
        'model': (None, 'whisper-large-v3'),
        'response_format': (None, 'json'),
        'prompt': (None, 'This audio may be in English, Afrikaans, Zulu, Xhosa, or Sesotho.'),
    }

    # If we already know the language, tell Whisper — improves transcript quality
    if language_hint:
        files['language'] = (None, language_hint)

    with httpx.Client(timeout=60.0) as client:
        response = client.post(GROQ_TRANSCRIPTION_URL, headers=headers, files=files)
        response.raise_for_status()

    transcript = response.json().get('text', '').strip()
    logger.info(f"Whisper transcript (lang_hint='{language_hint}'): '{transcript[:100]}'")
    return transcript


def detect_language_from_transcript(transcript: str, whisper_lang: str = '') -> tuple[str, str, float]:
    """LLM tiebreaker — only used when MMS-LID result is unsupported or low confidence."""
    if not transcript.strip():
        return 'Unsupported Language', 'unsupported', 0.0

    prompt = (
        "You are a linguistic expert in South African languages. "
        "The audio was recorded in South Africa and MUST be one of these 5 languages: "
        "English, Afrikaans, Zulu, Xhosa, or Sesotho.\n\n"
        "CRITICAL DISTINCTIONS:\n"
        "Xhosa vs Zulu — they look similar but differ:\n"
        "  Xhosa uses ndi- prefix: ndiyabona, ndifuna, ndiyathetha, molo, enkosi, ewe, hayi\n"
        "  Zulu uses ngi- prefix: ngibona, ngifuna, ngiyathetha, sawubona, ngiyabonga, yebo, cha\n\n"
        "Sesotho (Southern Sotho):\n"
        "  dumela, kea leboha, ke, ho, le, ba, sa, re, mo, se, ha, ntate, motho, batho\n\n"
        "Afrikaans (Germanic):\n"
        "  ek, jy, hy, sy, ons, julle, hulle, die, 'n, van, en, maar, baie, dankie, ja, nee\n\n"
        f"Whisper guess: '{whisper_lang}'\n"
        f"Transcript: \"{transcript}\"\n\n"
        "Reply with ONE word only: English, Afrikaans, Zulu, Xhosa, Sesotho, or Unknown"
    )

    headers = {
        'Authorization': f'Bearer {settings.groq_api_key}',
        'Content-Type': 'application/json',
    }
    payload = {
        'model': 'llama-3.3-70b-versatile',
        'messages': [
            {
                'role': 'system',
                'content': (
                    'You are an expert in South African languages. '
                    'Classify text as: English, Afrikaans, Zulu, Xhosa, Sesotho, or Unknown. '
                    'Xhosa uses ndi- prefix, Zulu uses ngi- prefix, Sesotho uses ke/ho/le. '
                    'Reply with exactly ONE word.'
                )
            },
            {'role': 'user', 'content': prompt}
        ],
        'temperature': 0.0,
        'max_tokens': 5,
    }

    with httpx.Client(timeout=30.0) as client:
        response = client.post(GROQ_CHAT_URL, headers=headers, json=payload)
        response.raise_for_status()
        detected = response.json()['choices'][0]['message']['content'].strip()

    logger.info(f"LLM tiebreaker result: '{detected}'")
    clean_language, code = map_language(detected.lower())
    confidence = 0.85 if clean_language != 'Unsupported Language' else 0.0
    return clean_language, code, confidence


def classify_with_groq(audio_bytes: bytes, filename: str = 'audio.wav') -> DetectionResult:
    start = time.time()
    mime = get_mime_type(filename)
    logger.info(f"Processing file: {filename}, mime: {mime}, size: {len(audio_bytes)} bytes")

    whisper_result = {'transcript': '', 'lang': ''}
    local_result = {'language': 'Unsupported Language', 'code': 'unsupported', 'confidence': 0.0}

    def run_whisper():
        try:
            headers_w = {'Authorization': f'Bearer {settings.groq_api_key}'}
            files_verbose = {
                'file': (filename, audio_bytes, mime),
                'model': (None, 'whisper-large-v3'),
                'response_format': (None, 'verbose_json'),
                'prompt': (None, 'This audio may be in English, Afrikaans, Zulu, Xhosa, or Sesotho.'),
            }
            with httpx.Client(timeout=60.0) as client:
                r = client.post(GROQ_TRANSCRIPTION_URL, headers=headers_w, files=files_verbose)
                r.raise_for_status()
                w = r.json()
            whisper_result['transcript'] = w.get('text', '').strip()
            whisper_result['lang'] = w.get('language', '')
            logger.info(f"Whisper: lang='{whisper_result['lang']}', text='{whisper_result['transcript'][:80]}'")
        except Exception as e:
            logger.warning(f"Whisper failed: {e}")

    def run_local():
        detector = get_detector()
        if not detector.ready:
            return
        lang, code, conf = detector.predict(audio_bytes, filename)
        local_result['language'] = lang
        local_result['code'] = code
        local_result['confidence'] = conf

    # Run Whisper + local classifier in parallel
    with concurrent.futures.ThreadPoolExecutor(max_workers=2) as ex:
        futures = [ex.submit(run_whisper), ex.submit(run_local)]
        concurrent.futures.wait(futures)

    transcript = whisper_result['transcript']
    whisper_lang = whisper_result['lang']
    local_language = local_result['language']
    local_code = local_result['code']
    local_confidence = local_result['confidence']

    logger.info(f"Results — Local: {local_language}({local_confidence:.2f}), Whisper lang: {whisper_lang}")

    # ── Decision logic ────────────────────────────────────────────────────────
    # Priority: Local trained classifier > keyword scan > LLM > Whisper lang field

    # Step 1: Local classifier — use it at any confidence above 0.30
    # Even low confidence is better than defaulting to English
    if local_language != 'Unsupported Language' and local_confidence >= 0.30:
        final_language, final_code, final_confidence = local_language, local_code, local_confidence
        logger.info(f"Final: Local classifier → {final_language} ({local_confidence:.3f})")
        processing_time = format_duration(start, time.time())
        return DetectionResult(
            language=final_language, code=final_code, confidence=final_confidence,
            transcript=transcript, processing_time=processing_time,
        )

    # Step 2: keyword scan on transcript
    keyword_language = 'Unsupported Language'
    keyword_code = 'unsupported'
    if transcript:
        t = transcript.lower()
        keyword_map = [
            (['afrikaans', 'afrikan', 'afrikaan', 'ek is', 'hoe gaan', 'baie dankie',
              'goeie more', 'goeie dag', 'ek praat', 'jy is', 'ons is', 'dankie',
              'asseblief', 'totsiens', 'welkom', 'verstaan', 'ek het', 'jy het',
              'dit is', 'wat is', 'hoe is', 'waar is', 'wanneer', 'lekker'],
             'Afrikaans', 'afr'),
            (['sawubona', 'sanibonani', 'ngiyabonga', 'yebo', 'ngifuna', 'ngibona',
              'isizulu', 'ngiyaphila', 'ngicela', 'ngiyazi', 'ngihamba',
              'ngikhona', 'siyabonga', 'umuntu', 'abantu', 'ubuntu'],
             'Zulu', 'zul'),
            (['molo', 'molweni', 'enkosi', 'ndiyabona', 'ndifuna', 'ndiyathetha',
              'isixhosa', 'ndiphila', 'ewe', 'hayi', 'ndim', 'ndiyazi',
              'ndicinga', 'siyabulela', 'umntu', 'abantu'],
             'Xhosa', 'xho'),
            (['dumela', 'dumelang', 'kea leboha', 'ke a leboha', 'sesotho', 'ke phela',
              'ke batla', 'ke a bona', 'ntate', 'motho', 'batho', 'lesotho', 'robala'],
             'Sesotho', 'sot'),
        ]
        for keywords, lang, code in keyword_map:
            if any(kw in t for kw in keywords):
                keyword_language, keyword_code = lang, code
                logger.info(f"Keyword scan: '{lang}' matched")
                break

    if keyword_language != 'Unsupported Language':
        final_language, final_code, final_confidence = keyword_language, keyword_code, 0.78
        logger.info(f"Final: keyword → {final_language}")
    else:
        # Step 3: LLM tiebreaker
        final_language, final_code, final_confidence = 'Unsupported Language', 'unsupported', 0.0
        if transcript:
            llm_lang, llm_code, llm_conf = detect_language_from_transcript(transcript, whisper_lang)
            if llm_lang == 'English' and local_language == 'Unsupported Language':
                final_language, final_code, final_confidence = llm_lang, llm_code, 0.50
            else:
                final_language, final_code, final_confidence = llm_lang, llm_code, llm_conf
            logger.info(f"Final: LLM → {final_language}")

        # Last resort: Whisper lang field
        if final_language == 'Unsupported Language':
            whisper_clean, whisper_code_val = map_language(whisper_lang.lower())
            if whisper_clean != 'Unsupported Language':
                final_language, final_code, final_confidence = whisper_clean, whisper_code_val, 0.55
                logger.info(f"Final: Whisper lang field → {final_language}")

    processing_time = format_duration(start, time.time())
    return DetectionResult(
        language=final_language,
        code=final_code,
        confidence=final_confidence,
        transcript=transcript,
        processing_time=processing_time,
    )


def classify_with_huggingface(audio_bytes: bytes) -> DetectionResult:
    """Legacy fallback — local classifier only."""
    start = time.time()
    detector = get_detector()
    lang, code, conf = detector.predict(audio_bytes, 'audio.wav')
    return DetectionResult(
        language=lang, code=code, confidence=conf,
        transcript='', processing_time=format_duration(start, time.time()),
    )


def classify_audio(audio_bytes: bytes, filename: str) -> DetectionResult:
    try:
        return classify_with_groq(audio_bytes, filename)
    except Exception as exc:
        logger.error(f"classify_with_groq failed: {exc}")
        # Last resort: MMS-LID only, no transcript
        if settings.hf_api_token:
            return classify_with_huggingface(audio_bytes)
        raise


def gemini_inference(prompt: str) -> str:
    headers = {
        'Content-Type': 'application/json',
        'x-goog-api-key': settings.gemini_api_key,
    }
    payload = {
        'contents': [{'parts': [{'text': prompt}]}],
    }

    with httpx.Client(timeout=60.0) as client:
        response = client.post(
            f'{GEMINI_URL}?key={settings.gemini_api_key}',
            json=payload,
            headers={'Content-Type': 'application/json'},
        )
        response.raise_for_status()
        data = response.json()
        return data.get('candidates', [{}])[0].get('content', {}).get('parts', [{}])[0].get('text', '')
