import httpx, os
from dotenv import load_dotenv
load_dotenv('.env')
token = os.getenv('HF_API_TOKEN')

test_files = [
    ('FLEURS_5_LANGUAGES/kaggle/working/FLEURS_5_LANGUAGES/Zulu/Zulu_1.wav', 'Zulu'),
    ('FLEURS_5_LANGUAGES/kaggle/working/FLEURS_5_LANGUAGES/Xhosa/Xhosa_1.wav', 'Xhosa'),
    ('FLEURS_5_LANGUAGES/kaggle/working/FLEURS_5_LANGUAGES/Afrikaans/Afrikaans_1.wav', 'Afrikaans'),
    ('FLEURS_5_LANGUAGES/kaggle/working/FLEURS_5_LANGUAGES/English/English_1.wav', 'English'),
]

for path, expected in test_files:
    with open(path, 'rb') as f:
        audio = f.read()
    resp = httpx.post(
        'https://api-inference.huggingface.co/models/facebook/mms-lid-126',
        content=audio,
        headers={'Authorization': f'Bearer {token}', 'Content-Type': 'audio/wav'},
        timeout=30
    )
    data = resp.json()
    top = data[:3] if isinstance(data, list) else data
    print(f'{expected}: status={resp.status_code} -> {top}')
