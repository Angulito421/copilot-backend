"""
schemas.py
==========
Modelos Pydantic para validación de requests y responses.
FastAPI los usa automáticamente para documentación y serialización.
"""

from typing import Optional
from pydantic import BaseModel, Field


# ── Requests ───────────────────────────────────────────────────

class ChatRequest(BaseModel):
    """Cuerpo del request para POST /chat"""
    message: str = Field(
        ...,
        min_length=1,
        max_length=1000,
        description="Mensaje de texto del usuario",
        examples=["¿Cuánto tiempo falta para llegar a Ica?"]
    )


# ── Responses ──────────────────────────────────────────────────

class ChatResponse(BaseModel):
    """Respuesta de POST /chat"""
    assistant_reply: str = Field(
        ...,
        description="Respuesta de texto del asistente"
    )
    audio_url: Optional[str] = Field(
        None,
        description="URL relativa del audio TTS generado (ej: /audio/abc123.mp3)"
    )


class TranscribeResponse(BaseModel):
    """Respuesta de POST /transcribe"""
    transcription: str = Field(
        ...,
        description="Texto transcrito del audio recibido"
    )


class AudioChatResponse(BaseModel):
    """Respuesta de POST /chat-from-audio (flujo completo de voz)"""
    transcription: str = Field(
        ...,
        description="Texto transcrito del audio del usuario"
    )
    assistant_reply: str = Field(
        ...,
        description="Respuesta de texto del asistente"
    )
    audio_url: Optional[str] = Field(
        None,
        description="URL relativa del audio TTS de la respuesta"
    )