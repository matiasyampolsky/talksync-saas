import asyncio, httpx, json, struct, math, random

def make_test_wav(duration_s=2, sample_rate=16000):
    """Generate a short WAV with a tone (not silence) to avoid VAD filtering."""
    n_samples = sample_rate * duration_s
    samples = []
    for i in range(n_samples):
        # Generate a 440Hz tone with some noise
        t = i / sample_rate
        val = 0.3 * math.sin(2 * math.pi * 440 * t) + 0.05 * random.random()
        samples.append(int(max(-1, min(1, val)) * 32767))
    
    pcm_data = struct.pack(f'<{len(samples)}h', *samples)
    
    header = struct.pack('<4sI4s', b'RIFF', 36 + len(pcm_data), b'WAVE')
    fmt = struct.pack('<4sIHHIIHH', b'fmt ', 16, 1, 1, sample_rate, sample_rate * 2, 2, 16)
    data_header = struct.pack('<4sI', b'data', len(pcm_data))
    
    return header + fmt + data_header + pcm_data

async def test_transcription():
    wav = make_test_wav()
    async with httpx.AsyncClient(timeout=30.0) as c:
        # Test 1: transcriptions endpoint with language=es
        print("=== TEST 1: /v1/audio/transcriptions language=es ===")
        r = await c.post(
            "http://whisper-core:8000/v1/audio/transcriptions",
            files={"file": ("test.wav", wav, "audio/wav")},
            data={
                "model": "Systran/faster-distil-whisper-large-v3",
                "language": "es",
                "response_format": "json",
            },
        )
        print(f"Status: {r.status_code}")
        print(f"Response: {r.json()}")
        
        # Test 2: transcriptions endpoint with language=he
        print("\n=== TEST 2: /v1/audio/transcriptions language=he ===")
        r = await c.post(
            "http://whisper-core:8000/v1/audio/transcriptions",
            files={"file": ("test.wav", wav, "audio/wav")},
            data={
                "model": "Systran/faster-distil-whisper-large-v3",
                "language": "he",
                "response_format": "json",
            },
        )
        print(f"Status: {r.status_code}")
        print(f"Response: {r.json()}")

        # Test 3: Check what params transcriptions actually accepts
        print("\n=== TEST 3: /v1/audio/transcriptions with verbose_json ===")
        r = await c.post(
            "http://whisper-core:8000/v1/audio/transcriptions",
            files={"file": ("test.wav", wav, "audio/wav")},
            data={
                "model": "Systran/faster-distil-whisper-large-v3",
                "language": "he",
                "response_format": "verbose_json",
            },
        )
        print(f"Status: {r.status_code}")
        resp = r.json()
        print(f"Language detected: {resp.get('language', 'N/A')}")
        print(f"Text: {resp.get('text', 'N/A')}")

if __name__ == "__main__":
    asyncio.run(test_transcription())
