from pydantic import BaseModel


class DetectionResult(BaseModel):
    language: str
    code: str
    confidence: float
    transcript: str
    processing_time: str


class GeminiActionRequest(BaseModel):
    action: str
    prompt: str | None = None


class GeminiActionResponse(BaseModel):
    result: str
    action: str
