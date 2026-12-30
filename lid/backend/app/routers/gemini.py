from fastapi import APIRouter
from ..schemas import GeminiActionRequest, GeminiActionResponse
from ..services import gemini_inference

router = APIRouter(prefix='/gemini', tags=['gemini'])


@router.post('/action', response_model=GeminiActionResponse)
async def gemini_action(request: GeminiActionRequest):
    prompt = request.prompt or ''
    result = gemini_inference(prompt)
    return GeminiActionResponse(result=result or 'No response from Gemini.', action=request.action)
