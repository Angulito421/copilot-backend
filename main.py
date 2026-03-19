"""
CoPilot — Backend FastAPI (v3)
Los archivos MP3 de TTS se guardan en la carpeta temporal del sistema
(ej: C:/Users/TU_USUARIO/AppData/Local/Temp en Windows,
     /tmp en Linux/Mac) — FUERA del proyecto.
Esto evita que Live Server detecte cambios de archivo y recargue la página.
"""

import os
import uuid
import asyncio
import logging
import tempfile
from pathlib import Path
from contextlib import asynccontextmanager

import config  # carga .env y valida API key

from fastapi import FastAPI, HTTPException, UploadFile, File
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles

from schemas import ChatRequest, ChatResponse, TranscribeResponse, AudioChatResponse
from openai_service import speech_to_text, chat_completion, text_to_speech

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)s  %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger("copilot")

# ── Carpeta de audio: FUERA del proyecto ──────────────────────
# tempfile.gettempdir() devuelve la carpeta temporal del sistema operativo.
# En Windows: C:\Users\<usuario>\AppData\Local\Temp
# En Linux/Mac: /tmp
# Live Server no monitorea esa carpeta, así que nunca recargará la página
# cuando se cree o borre un MP3.
AUDIO_DIR = Path(tempfile.gettempdir()) / "copilot_audio"
AUDIO_DIR.mkdir(exist_ok=True)

@asynccontextmanager
async def lifespan(app: FastAPI):
    logger.info("🚗  CoPilot backend arrancando...")
    logger.info(f"   Carpeta de audio TTS: {AUDIO_DIR}")
    # Limpiar MP3 viejos de sesiones anteriores
    for f in AUDIO_DIR.glob("*.mp3"):
        f.unlink(missing_ok=True)
    logger.info("   Carpeta limpia.")
    yield
    logger.info("🛑  CoPilot backend detenido.")

app = FastAPI(
    title="CoPilot API",
    description="Backend del asistente conversacional de conducción — Fase 1",
    version="1.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Servir los MP3 desde la carpeta temporal del sistema
app.mount("/audio", StaticFiles(directory=str(AUDIO_DIR)), name="audio")


# ── Endpoints ──────────────────────────────────────────────────

@app.get("/health", tags=["sistema"])
async def health():
    return {
        "status": "ok",
        "service": "CoPilot API",
        "phase": 1,
        "audio_dir": str(AUDIO_DIR),
        "openai_api_key_configured": bool(os.getenv("OPENAI_API_KEY")),
    }


@app.post("/chat", response_model=ChatResponse, tags=["chat"])
async def chat(request: ChatRequest):
    """Flujo: TEXTO → LLM → TTS"""
    logger.info(f"[/chat] Usuario: {request.message[:80]!r}")

    try:
        reply = await chat_completion(request.message)
    except Exception as e:
        logger.error(f"[/chat] Error LLM: {e}")
        raise HTTPException(status_code=502, detail=f"Error al generar respuesta: {e}")

    logger.info(f"[/chat] Asistente: {reply[:80]!r}")

    audio_url = None
    try:
        audio_url = await generate_tts_file(reply)
    except Exception as e:
        logger.warning(f"[/chat] TTS falló: {e}")

    return ChatResponse(assistant_reply=reply, audio_url=audio_url)


@app.post("/transcribe", response_model=TranscribeResponse, tags=["audio"])
async def transcribe(audio: UploadFile = File(...)):
    """Flujo: AUDIO → STT (solo transcripción, para pruebas)"""
    logger.info(f"[/transcribe] Archivo: {audio.filename}")

    audio_bytes = await audio.read()
    if not audio_bytes:
        raise HTTPException(status_code=400, detail="El archivo de audio está vacío.")

    try:
        text = await speech_to_text(audio_bytes, audio.filename or "audio.webm")
    except Exception as e:
        logger.error(f"[/transcribe] Error STT: {e}")
        raise HTTPException(status_code=502, detail=f"Error al transcribir: {e}")

    return TranscribeResponse(transcription=text)


@app.post("/chat-from-audio", response_model=AudioChatResponse, tags=["audio", "chat"])
async def chat_from_audio(audio: UploadFile = File(...)):
    """Flujo completo: AUDIO → STT → LLM → TTS"""
    logger.info(f"[/chat-from-audio] Archivo: {audio.filename}, tipo: {audio.content_type}")

    audio_bytes = await audio.read()
    if not audio_bytes:
        raise HTTPException(status_code=400, detail="El archivo de audio está vacío.")

    # 1. STT
    try:
        transcription = await speech_to_text(audio_bytes, audio.filename or "audio.webm")
    except Exception as e:
        logger.error(f"[/chat-from-audio] Error STT: {e}")
        raise HTTPException(status_code=502, detail=f"Error al transcribir: {e}")

    logger.info(f"[/chat-from-audio] Transcripción: {transcription!r}")

    if not transcription.strip():
        raise HTTPException(status_code=422, detail="No se detectó habla en el audio.")

    # 2. LLM
    try:
        reply = await chat_completion(transcription)
    except Exception as e:
        logger.error(f"[/chat-from-audio] Error LLM: {e}")
        raise HTTPException(status_code=502, detail=f"Error al generar respuesta: {e}")

    logger.info(f"[/chat-from-audio] Respuesta: {reply[:80]!r}")

    # 3. TTS
    audio_url = None
    try:
        audio_url = await generate_tts_file(reply)
    except Exception as e:
        logger.warning(f"[/chat-from-audio] TTS falló: {e}")

    return AudioChatResponse(
        transcription=transcription,
        assistant_reply=reply,
        audio_url=audio_url,
    )


# ── Helper TTS ─────────────────────────────────────────────────

async def generate_tts_file(text: str) -> str:
    """
    Guarda el MP3 en la carpeta temporal del sistema (fuera del proyecto)
    y programa su borrado a los 60 segundos.
    """
    audio_data = await text_to_speech(text)

    filename = f"{uuid.uuid4().hex}.mp3"
    filepath = AUDIO_DIR / filename
    filepath.write_bytes(audio_data)

    logger.info(f"[TTS] Guardado en: {filepath}")

    asyncio.get_event_loop().call_later(60, _delete_file, filepath)

    return f"/audio/{filename}"


def _delete_file(filepath: Path):
    try:
        filepath.unlink(missing_ok=True)
        logger.info(f"[cleanup] Borrado: {filepath.name}")
    except Exception as e:
        logger.warning(f"[cleanup] No se pudo borrar {filepath.name}: {e}")