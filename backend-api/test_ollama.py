import httpx, asyncio, json

async def test():
    async with httpx.AsyncClient(timeout=30) as c:
        # Test Ollama translation ES->HE
        print("=== TEST OLLAMA: ES -> HE ===")
        r = await c.post(
            "http://ollama-core:11434/api/generate",
            json={
                "model": "qwen2.5:3b",
                "prompt": "Hola, como estas hoy?",
                "system": "You are a professional human translator from Spanish to Hebrew. Translate the following Spanish text into natural, perfectly fluent Hebrew using ONLY Hebrew script characters. Output ONLY the final Hebrew translation.",
                "stream": False,
                "options": {"temperature": 0.15},
            },
        )
        print(f"Status: {r.status_code}")
        print(f"Translation: {r.json().get('response', 'ERROR')}")

        # Test Ollama translation HE->ES
        print("\n=== TEST OLLAMA: HE -> ES ===")
        r = await c.post(
            "http://ollama-core:11434/api/generate",
            json={
                "model": "qwen2.5:3b",
                "prompt": "שלום, מה שלומך היום?",
                "system": "You are a professional human translator from Hebrew to Spanish. Translate the following Hebrew text into natural, perfectly fluent Spanish (Castellano). Output ONLY the final Spanish translation.",
                "stream": False,
                "options": {"temperature": 0.15},
            },
        )
        print(f"Status: {r.status_code}")
        print(f"Translation: {r.json().get('response', 'ERROR')}")

asyncio.run(test())
