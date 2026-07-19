"""
TalkSync Pro SaaS — Commercial Backend API
Secure WebSocket pipeline with JWT auth, network-isolated AI calls,
and structured response payloads.
"""

import asyncio
import base64
import io
import json
import os
import struct
import time
from typing import Optional

import httpx
import numpy as np
from fastapi import FastAPI, WebSocket, WebSocketDisconnect, Query, HTTPException, status
from fastapi.middleware.cors import CORSMiddleware
from jose import jwt, JWTError

# ══════════════════════════════════════════════
# Configuration
# ══════════════════════════════════════════════
WHISPER_URL = os.getenv("WHISPER_URL", "http://whisper-core:8000")
OLLAMA_URL = os.getenv("OLLAMA_URL", "http://ollama-core:11434")
TTS_URL = os.getenv("TTS_URL", "http://tts-core:5002")
LLM_MODEL = os.getenv("LLM_MODEL", "qwen2.5:3b")
JWT_SECRET = os.getenv("JWT_SECRET", "ts-prod-secret-change-in-production-2026")
JWT_ALGORITHM = os.getenv("JWT_ALGORITHM", "HS256")
ENVIRONMENT = os.getenv("ENVIRONMENT", "development")

# VAD Configuration
SILENCE_THRESHOLD = 0.003
SILENCE_DURATION_MS = 1600
MIN_SPEECH_DURATION_S = 0.4
SAMPLE_RATE = 16000
BYTES_PER_SAMPLE = 2

# ══════════════════════════════════════════════
# App Setup
# ══════════════════════════════════════════════
app = FastAPI(
    title="TalkSync Pro API",
    description="Commercial bilateral voice translation SaaS — Español ↔ עברית",
    version="2.0.0",
    docs_url="/v1/docs" if ENVIRONMENT != "production" else None,
    redoc_url=None,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# ══════════════════════════════════════════════
# Auth Utilities
# ══════════════════════════════════════════════
def verify_token(token: str) -> dict:
    """Verify JWT and return payload. Returns guest payload in dev mode."""
    if ENVIRONMENT == "development" and (not token or token == "dev"):
        return {"sub": "dev-user", "tier": "pro", "lang_pairs": ["es-he", "he-es"]}
    try:
        payload = jwt.decode(token, JWT_SECRET, algorithms=[JWT_ALGORITHM])
        return payload
    except JWTError:
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="Invalid token")


# ══════════════════════════════════════════════
# Audio Utilities
# ══════════════════════════════════════════════
def compute_rms(audio_bytes: bytes) -> float:
    if len(audio_bytes) < 2:
        return 0.0
    samples = np.frombuffer(audio_bytes, dtype=np.int16).astype(np.float32) / 32768.0
    return float(np.sqrt(np.mean(samples ** 2)))


def pcm_to_wav(pcm: bytes, sr: int = 16000, ch: int = 1, bits: int = 16) -> bytes:
    sz = len(pcm)
    br = sr * ch * (bits // 8)
    ba = ch * (bits // 8)
    buf = io.BytesIO()
    buf.write(b"RIFF")
    buf.write(struct.pack("<I", 36 + sz))
    buf.write(b"WAVE")
    buf.write(b"fmt ")
    buf.write(struct.pack("<IHHIIHH", 16, 1, ch, sr, br, ba, bits))
    buf.write(b"data")
    buf.write(struct.pack("<I", sz))
    buf.write(pcm)
    return buf.getvalue()


# ══════════════════════════════════════════════
# AI Pipeline Stages
# ══════════════════════════════════════════════
import re


async def stt_transcribe(wav: bytes, lang: str) -> Optional[str]:
    """Stage 1 — Speech-to-Text via Whisper (ai-internal-net).
    NOTE: The distil model outputs English regardless of input language.
    We use it as an intermediate English transcript, then LLM translates."""
    lang_code = "es" if lang == "es" else "he"
    try:
        async with httpx.AsyncClient(timeout=45.0) as c:
            r = await c.post(
                f"{WHISPER_URL}/v1/audio/transcriptions",
                files={"file": ("audio.wav", wav, "audio/wav")},
                data={
                    "model": "Systran/faster-distil-whisper-large-v3",
                    "language": lang_code,
                    "response_format": "json",
                    "vad_filter": "true",
                    "vad_parameters": json.dumps({"min_silence_duration_ms": 500, "speech_pad_ms": 100}),
                },
            )
            r.raise_for_status()
            text = r.json().get("text", "").strip()
            print(f"[STT RAW] lang={lang_code}, raw_output='{text}'")
            if not text:
                return None

            # Filter out common Whisper silence/noise hallucinations
            hallucinations = {
                "thank you.", "thank you", "thanks for watching.", "thanks for watching",
                "subtitles by", "amara.org", "i don't know.", "i don't know",
                "subtítulos por", "you", "the end", "suscríbete", "subscribe", "---",
                "תודה.", "תודה רבה.", "צפייה נעימה", "כתוביות", "by", "bye",
                "gracias.", "gracias por ver.", "you're welcome.",
            }
            if text.lower().strip('.!? ') in hallucinations or len(text) < 3:
                print(f"[STT FILTER] Hallucination filtered: '{text}'")
                return None

            return text
    except Exception as e:
        print(f"[STT ERR] {e}")
        return None


async def llm_translate(text: str, from_lang: str, to_lang: str) -> Optional[str]:
    """Translate text from one language to another via Ollama LLM.
    Supported lang codes: 'en', 'es', 'he'."""
    if not text:
        return None

    lang_names = {"en": "English", "es": "Spanish (Castellano)", "he": "Hebrew"}
    from_name = lang_names.get(from_lang, from_lang)
    to_name = lang_names.get(to_lang, to_lang)

    if to_lang == "he":
        system_prompt = (
            f"You are a professional translator from {from_name} to Hebrew. "
            "Translate the text into natural Hebrew using ONLY Hebrew script (אותיות עבריות). "
            "Never use Latin alphabet, English, or transliteration. "
            "Output ONLY the Hebrew translation, nothing else."
        )
    elif to_lang == "es":
        system_prompt = (
            f"You are a professional translator from {from_name} to Spanish. "
            "Translate the text into natural, fluent Spanish (Castellano). "
            "Output ONLY the Spanish translation using Spanish letters, nothing else."
        )
    else:
        system_prompt = (
            f"Translate the following {from_name} text into {to_name}. "
            "Output ONLY the translation, nothing else."
        )

    try:
        async with httpx.AsyncClient(timeout=60.0) as c:
            r = await c.post(
                f"{OLLAMA_URL}/api/generate",
                json={
                    "model": LLM_MODEL,
                    "prompt": text,
                    "system": system_prompt,
                    "stream": False,
                    "options": {
                        "num_ctx": 512,
                        "temperature": 0.1,
                        "top_p": 0.85,
                        "repeat_penalty": 1.1,
                        "num_predict": 256,
                    },
                    "keep_alive": "10m",
                },
            )
            r.raise_for_status()
            result = r.json().get("response", "").strip()
            print(f"[LLM] {from_lang}->{to_lang}: '{text[:50]}' => '{result[:80]}'")
            return result or None
    except Exception as e:
        print(f"[LLM ERR] {e}")
        return None


async def tts_synthesize(text: str, lang: str) -> Optional[bytes]:
    """Stage 3 — Text-to-Speech via Coqui (ai-internal-net)."""
    if not text:
        return None
    try:
        async with httpx.AsyncClient(timeout=30.0) as c:
            r = await c.get(
                f"{TTS_URL}/api/tts",
                params={"text": text, "language_id": lang},
            )
            r.raise_for_status()
            return r.content
    except Exception as e:
        print(f"[TTS ERR] {e}")
        return None


# ══════════════════════════════════════════════
# Health & Info Endpoints
# ══════════════════════════════════════════════
@app.get("/health")
async def health():
    return {"status": "healthy", "service": "backend-api", "version": "2.0.0", "ts": time.time()}


@app.get("/v1/status")
async def system_status():
    """Check connectivity to all AI engines."""
    checks = {}
    async with httpx.AsyncClient(timeout=5.0) as c:
        for name, url in [("whisper", f"{WHISPER_URL}/health"), ("ollama", f"{OLLAMA_URL}/api/tags"), ("tts", TTS_URL)]:
            try:
                r = await c.get(url)
                checks[name] = {"status": "ok", "code": r.status_code}
            except Exception as e:
                checks[name] = {"status": "error", "detail": str(e)}
    all_ok = all(v["status"] == "ok" for v in checks.values())
    return {"healthy": all_ok, "engines": checks}


# ══════════════════════════════════════════════
# WebSocket: /v1/converse — Full-Duplex Translation
# ══════════════════════════════════════════════
@app.websocket("/v1/converse")
async def converse(websocket: WebSocket, token: str = Query(default="dev")):
    """Authenticated WebSocket endpoint for bilateral voice translation."""

    # ── Auth ──
    try:
        user = verify_token(token)
    except HTTPException:
        await websocket.close(code=4001, reason="Unauthorized")
        return

    await websocket.accept()
    user_id = user.get("sub", "anonymous")
    print(f"[WS] Connected: {user_id}")

    # ── Init config ──
    try:
        init_raw = await asyncio.wait_for(websocket.receive_text(), timeout=10.0)
        config = json.loads(init_raw)
        source_lang = config.get("source_lang", "es")
        target_lang = config.get("target_lang", "he")
    except Exception:
        source_lang, target_lang = "es", "he"

    await websocket.send_text(json.dumps({
        "type": "session",
        "user": user_id,
        "source_lang": source_lang,
        "target_lang": target_lang,
        "model": LLM_MODEL,
    }))

    # ── State ──
    audio_buffer = bytearray()
    silence_start: Optional[float] = None
    processing_lock = asyncio.Lock()
    session_stats = {"messages": 0, "total_latency_ms": 0}

    async def run_pipeline(audio_data: bytes, seq: int):
        """Execute full STT→LLM(2-step)→TTS pipeline.
        Whisper distil outputs English. We translate EN→source_lang and EN→target_lang."""
        t0 = time.time()

        async def send_status(stage: str):
            await websocket.send_text(json.dumps({"type": "status", "stage": stage, "seq": seq}))

        try:
            # ── STT (outputs English regardless of input language) ──
            await send_status("stt")
            wav = pcm_to_wav(audio_data)
            en_transcript = await stt_transcribe(wav, source_lang)
            if not en_transcript:
                await websocket.send_text(json.dumps({
                    "type": "error", "code": "STT_EMPTY", "message": "No se detectó voz", "seq": seq
                }))
                return

            print(f"[PIPELINE] seq={seq} STT English intermediate: '{en_transcript}'")

            # ── LLM: 2-step translation from English intermediate ──
            await send_status("llm")

            # Run both translations concurrently for speed
            source_text_task = llm_translate(en_transcript, "en", source_lang)
            target_text_task = llm_translate(en_transcript, "en", target_lang)
            source_text, translated = await asyncio.gather(source_text_task, target_text_task)

            # Send transcript (what the user said, in their language)
            if source_text:
                await websocket.send_text(json.dumps({
                    "type": "transcript", "lang": source_lang, "text": source_text, "seq": seq
                }))
            else:
                # Fallback: show the English transcript
                await websocket.send_text(json.dumps({
                    "type": "transcript", "lang": source_lang, "text": en_transcript, "seq": seq
                }))

            # Send translation (in the target language)
            if not translated:
                await websocket.send_text(json.dumps({
                    "type": "error", "code": "LLM_FAIL", "message": "Error en la traducción", "seq": seq
                }))
                return

            latency_ms = round((time.time() - t0) * 1000)
            await websocket.send_text(json.dumps({
                "type": "translation",
                "lang": target_lang,
                "original": source_text or en_transcript,
                "translated": translated,
                "seq": seq,
                "latency_ms": latency_ms,
            }))

            # ── TTS ──
            await send_status("tts")
            audio_out = await tts_synthesize(translated, target_lang)
            if audio_out:
                await websocket.send_text(json.dumps({
                    "type": "audio",
                    "format": "wav",
                    "data": base64.b64encode(audio_out).decode(),
                    "seq": seq,
                }))

            # ── Complete ──
            total_ms = round((time.time() - t0) * 1000)
            session_stats["messages"] += 1
            session_stats["total_latency_ms"] += total_ms

            await websocket.send_text(json.dumps({
                "type": "complete",
                "seq": seq,
                "latency_ms": total_ms,
                "avg_latency_ms": round(session_stats["total_latency_ms"] / session_stats["messages"]),
            }))
            print(f"[PIPELINE] seq={seq} done in {total_ms}ms")

        except Exception as e:
            print(f"[PIPELINE ERR] seq={seq}: {e}")
            try:
                await websocket.send_text(json.dumps({
                    "type": "error", "code": "PIPELINE_ERR", "message": str(e), "seq": seq
                }))
            except Exception:
                pass

    # ── Receive loop ──
    seq_counter = 0
    try:
        while True:
            msg = await websocket.receive()

            if "bytes" in msg and msg["bytes"]:
                chunk = msg["bytes"]
                audio_buffer.extend(chunk)
                rms = compute_rms(chunk)
                if len(audio_buffer) % 32768 == 0 or len(audio_buffer) < 16384:
                    print(f"[WS AUDIO] chunk_len={len(chunk)} bytes, rms={rms:.4f}, total_buf={len(audio_buffer)}")

                if rms < SILENCE_THRESHOLD:
                    if silence_start is None:
                        silence_start = time.time()
                    elif (
                        not processing_lock.locked()
                        and (time.time() - silence_start) * 1000 >= SILENCE_DURATION_MS
                        and len(audio_buffer) > SAMPLE_RATE * BYTES_PER_SAMPLE * MIN_SPEECH_DURATION_S
                    ):
                        async with processing_lock:
                            seq_counter += 1
                            snapshot = bytes(audio_buffer)
                            audio_buffer.clear()
                            silence_start = None
                            print(f"[WS VAD] Speech ended (silence > {SILENCE_DURATION_MS}ms). Triggering seq={seq_counter} ({len(snapshot)} bytes)")
                            asyncio.create_task(run_pipeline(snapshot, seq_counter))
                else:
                    silence_start = None

            elif "text" in msg and msg["text"]:
                print(f"[WS TEXT] Received: {msg['text']}, current_buf={len(audio_buffer)}")
                try:
                    cmd = json.loads(msg["text"])
                    action = cmd.get("action")

                    if action == "flush" and not processing_lock.locked():
                        print(f"[WS FLUSH] Action flush received with buffer len={len(audio_buffer)}")
                        if len(audio_buffer) > 0:
                            async with processing_lock:
                                seq_counter += 1
                                snapshot = bytes(audio_buffer)
                                audio_buffer.clear()
                                silence_start = None
                                print(f"[WS FLUSH] Triggering pipeline seq={seq_counter} ({len(snapshot)} bytes)")
                                asyncio.create_task(run_pipeline(snapshot, seq_counter))
                        else:
                            print("[WS FLUSH] Buffer empty, nothing to flush")

                    elif action == "set_lang":
                        source_lang = cmd.get("source_lang", source_lang)
                        target_lang = cmd.get("target_lang", target_lang)
                        print(f"[WS LANG] Set explicit lang: src={source_lang}, tgt={target_lang}")
                        await websocket.send_text(json.dumps({
                            "type": "config",
                            "source_lang": source_lang,
                            "target_lang": target_lang,
                        }))

                    elif action == "switch":
                        source_lang, target_lang = target_lang, source_lang
                        await websocket.send_text(json.dumps({
                            "type": "config",
                            "source_lang": source_lang,
                            "target_lang": target_lang,
                        }))

                    elif action == "ping":
                        await websocket.send_text(json.dumps({"type": "pong", "ts": time.time()}))

                except json.JSONDecodeError:
                    pass

    except WebSocketDisconnect:
        print(f"[WS] Disconnected: {user_id} | msgs={session_stats['messages']}")
    except Exception as e:
        print(f"[WS] Error: {e}")
