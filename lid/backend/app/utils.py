import time


def map_language(code: str) -> tuple[str, str]:
    mapping = {
        # Full names
        'english': ('English', 'eng'),
        'english-us': ('English', 'eng'),
        'english-uk': ('English', 'eng'),
        'afrikaans': ('Afrikaans', 'afr'),
        'zulu': ('Zulu', 'zul'),
        'xhosa': ('Xhosa', 'xho'),
        'sesotho': ('Sesotho', 'sot'),
        'sotho': ('Sesotho', 'sot'),
        'southern sotho': ('Sesotho', 'sot'),
        'south sotho': ('Sesotho', 'sot'),
        'unknown': ('Unsupported Language', 'unsupported'),
        # ISO 639-1 codes (what Groq Whisper returns)
        'en': ('English', 'eng'),
        'af': ('Afrikaans', 'afr'),
        'zu': ('Zulu', 'zul'),
        'xh': ('Xhosa', 'xho'),
        'st': ('Sesotho', 'sot'),
        'nso': ('Sesotho', 'sot'),   # Northern Sotho — map to Sesotho
        'tn': ('Sesotho', 'sot'),    # Tswana — close to Sesotho family
        # ISO 639-3 codes
        'eng': ('English', 'eng'),
        'afr': ('Afrikaans', 'afr'),
        'zul': ('Zulu', 'zul'),
        'xho': ('Xhosa', 'xho'),
        'sot': ('Sesotho', 'sot'),
        'ssw': ('Zulu', 'zul'),      # Swati — closely related to Zulu
    }

    normalized = code.lower().strip()
    if normalized in mapping:
        return mapping[normalized]
    return ('Unsupported Language', 'unsupported')


def get_mime_type(filename: str) -> str:
    ext = filename.lower().rsplit('.', 1)[-1] if '.' in filename else ''
    mime_map = {
        'wav': 'audio/wav',
        'mp3': 'audio/mpeg',
        'mpeg': 'audio/mpeg',
        'm4a': 'audio/mp4',
        'mp4': 'audio/mp4',
        'flac': 'audio/flac',
        'ogg': 'audio/ogg',
        'webm': 'audio/webm',
        'opus': 'audio/opus',
    }
    return mime_map.get(ext, 'audio/wav')


def format_duration(start: float, end: float) -> str:
    return f"{end - start:.2f} sec"
