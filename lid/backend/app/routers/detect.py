from fastapi import APIRouter, File, UploadFile, HTTPException
from ..schemas import DetectionResult
from ..services import classify_audio

router = APIRouter(prefix='/detect', tags=['detection'])


async def _run_detection(audio: UploadFile) -> DetectionResult:
    if not audio.content_type.startswith('audio/'):
        raise HTTPException(status_code=400, detail='Uploaded file must be audio.')

    audio_bytes = await audio.read()

    try:
        return classify_audio(audio_bytes, audio.filename)
    except Exception as exc:
        raise HTTPException(status_code=502, detail=f'Groq Whisper request failed: {exc}')


@router.post('/upload', response_model=DetectionResult)
async def upload_detection(audio: UploadFile = File(...)):
    return await _run_detection(audio)


@router.post('/live', response_model=DetectionResult)
async def live_detection(audio: UploadFile = File(...)):
    return await _run_detection(audio)
