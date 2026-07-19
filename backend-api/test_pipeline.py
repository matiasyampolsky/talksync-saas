import httpx, asyncio, json

async def test():
    async with httpx.AsyncClient(timeout=60) as c:
        # Simulate what happens when user speaks Spanish:
        # Whisper gives English, then we translate EN->ES (transcript) and EN->HE (translation)
        en_text = "Hello, how are you today? I want to know if you can hear me well."

        print("=== SIMULATED PIPELINE: User speaks SPANISH ===")
        print(f"Whisper English output: '{en_text}'")

        # Step 1: EN -> ES (show what user said in Spanish)
        print("\n--- Step 1: EN -> ES (transcript) ---")
        r1 = await c.post(
            "http://ollama-core:11434/api/generate",
            json={
                "model": "qwen2.5:3b",
                "prompt": en_text,
                "system": "You are a professional translator from English to Spanish. Translate the text into natural, fluent Spanish (Castellano). Output ONLY the Spanish translation using Spanish letters, nothing else.",
                "stream": False,
                "options": {"temperature": 0.1},
            },
        )
        es_text = r1.json().get("response", "").strip()
        print(f"Result (ES): '{es_text}'")

        # Step 2: EN -> HE (the translation)
        print("\n--- Step 2: EN -> HE (translation) ---")
        r2 = await c.post(
            "http://ollama-core:11434/api/generate",
            json={
                "model": "qwen2.5:3b",
                "prompt": en_text,
                "system": "You are a professional translator from English to Hebrew. Translate the text into natural Hebrew using ONLY Hebrew script. Never use Latin alphabet, English, or transliteration. Output ONLY the Hebrew translation, nothing else.",
                "stream": False,
                "options": {"temperature": 0.1},
            },
        )
        he_text = r2.json().get("response", "").strip()
        print(f"Result (HE): '{he_text}'")

        # Now simulate user speaks Hebrew:
        en_text2 = "I think you do what I want to do"

        print("\n\n=== SIMULATED PIPELINE: User speaks HEBREW ===")
        print(f"Whisper English output: '{en_text2}'")

        # Step 1: EN -> HE (show what user said in Hebrew)
        print("\n--- Step 1: EN -> HE (transcript) ---")
        r3 = await c.post(
            "http://ollama-core:11434/api/generate",
            json={
                "model": "qwen2.5:3b",
                "prompt": en_text2,
                "system": "You are a professional translator from English to Hebrew. Translate the text into natural Hebrew using ONLY Hebrew script. Never use Latin alphabet, English, or transliteration. Output ONLY the Hebrew translation, nothing else.",
                "stream": False,
                "options": {"temperature": 0.1},
            },
        )
        he_text2 = r3.json().get("response", "").strip()
        print(f"Result (HE): '{he_text2}'")

        # Step 2: EN -> ES (the translation)
        print("\n--- Step 2: EN -> ES (translation) ---")
        r4 = await c.post(
            "http://ollama-core:11434/api/generate",
            json={
                "model": "qwen2.5:3b",
                "prompt": en_text2,
                "system": "You are a professional translator from English to Spanish. Translate the text into natural, fluent Spanish (Castellano). Output ONLY the Spanish translation using Spanish letters, nothing else.",
                "stream": False,
                "options": {"temperature": 0.1},
            },
        )
        es_text2 = r4.json().get("response", "").strip()
        print(f"Result (ES): '{es_text2}'")

asyncio.run(test())
