# LinguaDetect AI

A production-ready voice language detection web app built with React, TypeScript, Tailwind CSS, FastAPI, and Groq Whisper.

## What it does

- Detects spoken language from uploaded or recorded audio
- Supports English, Afrikaans, Zulu, Xhosa, and Sesotho only
- Uses Groq Whisper for speech-to-text and language detection
- Optional Gemini AI actions: translate, summarize, explain, or ask
- Docker-ready frontend and backend deployment

## Project structure

```
lid/
  .env
  .env.example
  .gitignore
  package.json
  docker-compose.yml
  frontend/
    package.json
    Dockerfile
    src/
      App.tsx
      services/api.ts
      types.ts
    ...
  backend/
    requirements.txt
    Dockerfile
    app/
      main.py
      config.py
      routers/
      services.py
      schemas.py
      utils.py
```

## Setup

1. Install frontend dependencies:

```powershell
cd d:\Prompt_class\lid\frontend
npm install
```

2. Install backend dependencies:

```powershell
cd d:\Prompt_class\lid\backend
python -m pip install -r requirements.txt
```

3. Create a local `.env` from `.env.example` and set your keys.

4. Start both services locally:

```powershell
cd d:\Prompt_class\lid
docker-compose up --build
```

## Local development without Docker

- Frontend: `cd d:\Prompt_class\lid\frontend && npm run dev`
- Backend: `cd d:\Prompt_class\lid\backend && uvicorn backend.app.main:app --reload --host 0.0.0.0 --port 8000`

## API endpoints

- `POST /detect/upload` — upload audio for language detection
- `POST /detect/live` — upload audio for live-style detection
- `POST /gemini/action` — request Gemini AI actions on the transcript

## Supported languages

- English — `eng`
- Afrikaans — `afr`
- Zulu — `zul`
- Xhosa — `xho`
- Sesotho — `sot`

## Notes

- `.env` is ignored by git; store your own keys locally.
- `.env.example` contains placeholders only.
- The backend loads API keys from environment variables before sending requests to Groq or Gemini.
