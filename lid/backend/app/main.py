import logging
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from .routers.detect import router as detect_router
from .routers.gemini import router as gemini_router

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s [%(levelname)s] %(name)s: %(message)s',
)

app = FastAPI(title='LinguaDetect AI', version='1.0.0')

app.add_middleware(
    CORSMiddleware,
    allow_origins=['*'],
    allow_credentials=True,
    allow_methods=['*'],
    allow_headers=['*'],
)

app.include_router(detect_router)
app.include_router(gemini_router)


@app.get('/')
async def health_check():
    return {'status': 'ok', 'service': 'LinguaDetect AI Backend'}
