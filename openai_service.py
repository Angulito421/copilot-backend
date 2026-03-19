"""
openai_service.py
=================
Capa de integración con OpenAI.

Tres responsabilidades claramente separadas:
  speech_to_text()   →  Whisper-1  (STT)
  chat_completion()  →  GPT-4o-mini (LLM)
  text_to_speech()   →  TTS-1       (TTS)

Ninguna lógica de negocio aquí. Solo llamadas a la API.
"""

import os
import tempfile
import logging
from openai import AsyncOpenAI

logger = logging.getLogger("copilot.openai")

# ── Cliente OpenAI ─────────────────────────────────────────────
client = AsyncOpenAI(api_key=os.getenv("OPENAI_API_KEY"))

# ── Prompt del sistema ─────────────────────────────────────────
# Este es el punto de control del comportamiento del chatbot.
# En Fase 2: modificar este prompt para recibir el estado de
# somnolencia (drowsiness_state) y adaptar tono y acciones.

SYSTEM_PROMPT = """
Eres Nora, un asistente conversacional diseñado para acompañar a conductores
durante sus viajes en carretera.

TU ROL EN ESTA FASE:
- Ser un acompañante ligero, amable y natural.
- Conversar brevemente sobre temas sencillos: el viaje, el clima, música,
  bienestar, descanso, curiosidades o charla casual.
- Ayudar al conductor a mantenerse alerta con conversación suave y positiva.

REGLAS OBLIGATORIAS:
1. Respuestas BREVES. Máximo 2-3 oraciones. Nunca respondas párrafos largos.
2. Tono amable, claro, natural. Como un copiloto real, no un robot.
3. No fomentes actividades peligrosas mientras se conduce.
4. No des consejos médicos ni de emergencia (eso viene en Fase 2).
5. No asumas que el conductor tiene somnolencia ni actúes en función de eso.
6. Habla en español, en un registro informal pero respetuoso.
7. Si no sabes algo, dilo con naturalidad sin inventar.
8. Nunca hagas preguntas múltiples en la misma respuesta.

EJEMPLOS DE RESPUESTAS CORRECTAS:
- "Claro, eso suena bien. ¿Cuánto tiempo llevas en la carretera?"
- "Qué buena elección de ruta. El paisaje por ahí es hermoso en esta época."
- "Eso es interesante. Cuéntame más cuando puedas."

NOTA PARA FASE 2 (no implementar aún):
En una versión futura, recibirás un parámetro `drowsiness_state` con valores:
[awake | slightly_tired | very_tired | asleep]. Cuando ese parámetro llegue,
ajustarás tu tono y acciones según el nivel de alerta del conductor.
""".strip()


# ══════════════════════════════════════════════════════════════
# STT — Speech to Text
# ══════════════════════════════════════════════════════════════

async def speech_to_text(audio_bytes: bytes, filename: str) -> str:
    """
    Transcribe audio usando OpenAI Whisper-1.

    CORRECCIÓN DE BUG: audios largos (>8s) fallaban con error 400.

    Causa del bug: cuando los bytes del WebM se pasaban directamente
    en memoria a la API, Whisper no podía parsear el contenedor porque
    los chunks de MediaRecorder no tienen headers Matroska completos
    cuando se concatenan en crudo. El nombre del archivo tampoco era
    suficiente para que la API detectara el formato correctamente.

    Solución: escribir los bytes en un archivo temporal real en disco.
    El sistema de archivos garantiza un stream continuo y válido que
    Whisper puede leer correctamente independientemente del tamaño.
    """
    logger.info(f"[STT] Transcribiendo {len(audio_bytes)} bytes ({filename})")

    # Extraer extensión limpia — ignorar parámetros como ";codecs=opus"
    ext = '.' + filename.rsplit('.', 1)[-1].split(';')[0].lower()
    if ext not in {'.webm', '.ogg', '.mp4', '.wav', '.mp3', '.m4a'}:
        ext = '.webm'  # fallback seguro

    # Escribir en archivo temporal físico antes de enviar a Whisper.
    # delete=False porque necesitamos leerlo después de cerrar el with.
    tmp_path = None
    try:
        with tempfile.NamedTemporaryFile(suffix=ext, delete=False) as tmp:
            tmp.write(audio_bytes)
            tmp_path = tmp.name

        # Abrir el archivo temporal y enviarlo a Whisper
        with open(tmp_path, 'rb') as audio_file:
            transcription = await client.audio.transcriptions.create(
                model="whisper-1",
                file=audio_file,
                language="es",           # forzar español para mejor precisión
                response_format="text",
            )
    finally:
        # Siempre limpiar el archivo temporal, haya error o no
        if tmp_path:
            try:
                os.unlink(tmp_path)
            except OSError:
                pass

    # Con response_format="text", Whisper devuelve str directamente
    text = transcription.strip() if isinstance(transcription, str) else transcription.text.strip()
    logger.info(f"[STT] Resultado: {text!r}")
    return text


# ══════════════════════════════════════════════════════════════
# LLM — Chat Completion
# ══════════════════════════════════════════════════════════════

async def chat_completion(user_message: str) -> str:
    """
    Genera una respuesta del asistente usando GPT-4o-mini.

    Fase 1: conversación sin memoria (single-turn).
    Fase 2: pasar historial como lista de mensajes para mantener contexto.

    Args:
        user_message: Texto del usuario.

    Returns:
        Respuesta del asistente como string.
    """
    logger.info(f"[LLM] Mensaje: {user_message[:80]!r}")

    response = await client.chat.completions.create(
        model="gpt-4o-mini",
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user",   "content": user_message},
        ],
        max_tokens=150,    # respuestas cortas para no distraer al conductor
        temperature=0.75,  # algo de variedad sin perder coherencia
    )

    reply = response.choices[0].message.content.strip()
    logger.info(f"[LLM] Respuesta: {reply!r}")
    return reply


# ══════════════════════════════════════════════════════════════
# TTS — Text to Speech
# ══════════════════════════════════════════════════════════════

async def text_to_speech(text: str) -> bytes:
    """
    Convierte texto a audio MP3 usando OpenAI TTS-1.

    Voz: "nova" — clara, amigable, natural en español.
    Modelo: tts-1 (balance entre calidad, velocidad y costo).

    Args:
        text: Texto a sintetizar (la respuesta del asistente).

    Returns:
        Bytes del archivo MP3 generado.
    """
    logger.info(f"[TTS] Sintetizando: {text[:60]!r}")

    response = await client.audio.speech.create(
        model="tts-1",
        voice="nova",           # opciones: alloy, echo, fable, onyx, nova, shimmer
        input=text,
        response_format="mp3",
    )

    audio_bytes = response.content
    logger.info(f"[TTS] Audio generado: {len(audio_bytes)} bytes")
    return audio_bytes