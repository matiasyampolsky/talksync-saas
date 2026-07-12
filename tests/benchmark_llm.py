import asyncio
import httpx

async def test_all():
    async with httpx.AsyncClient(timeout=30.0) as c:
        # Test 1: Spanish to Hebrew
        prompt_es = "Hola, ¿cómo estás hoy? Quiero saber si puedes escucharme bien y si la traducción es correcta."
        system_es_he = (
            "You are a professional human translator from Spanish to Hebrew. "
            "Translate the following Spanish text into natural, perfectly fluent Hebrew using ONLY Hebrew script characters (alef-bet / עברית). "
            "Never use Latin alphabet, English, or transliteration. Output ONLY the final Hebrew translation, without introductory or explanatory text."
        )
        r1 = await c.post(
            "http://ollama-core:11434/api/generate",
            json={
                "model": "phi3",
                "prompt": prompt_es,
                "system": system_es_he,
                "stream": False,
                "options": {"num_ctx": 512, "temperature": 0.1, "num_predict": 256}
            }
        )
        print("=== TEST ES -> HE ===")
        print("PROMPT:", prompt_es)
        print("RESULT:", r1.json().get("response", "").strip())
        print("---------------------")

        # Test 2: Hebrew to Spanish
        prompt_he = "שלום, מה שלומך היום? אני רוצה לדעת אם אתה שומע אותי טוב ואם התרגום נכון."
        system_he_es = (
            "You are a professional human translator from Hebrew to Spanish. "
            "Translate the following Hebrew text into natural, perfectly fluent Spanish (Castellano). "
            "Output ONLY the final Spanish translation using normal Spanish letters, without introductory or explanatory text or Hebrew letters."
        )
        r2 = await c.post(
            "http://ollama-core:11434/api/generate",
            json={
                "model": "phi3",
                "prompt": prompt_he,
                "system": system_he_es,
                "stream": False,
                "options": {"num_ctx": 512, "temperature": 0.1, "num_predict": 256}
            }
        )
        print("=== TEST HE -> ES ===")
        print("PROMPT:", prompt_he)
        print("RESULT:", r2.json().get("response", "").strip())
        print("---------------------")

if __name__ == "__main__":
    asyncio.run(test_all())
