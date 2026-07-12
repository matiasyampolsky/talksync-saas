import urllib.request
import json

def test_stream(prompt, target_lang):
    print(f"\n=== STREAMING TEST [{target_lang}] ===")
    system = (
        "You are a professional human translator from Spanish to Hebrew. Translate the following Spanish text into natural, perfectly fluent Hebrew using ONLY Hebrew script characters (alef-bet / עברית). Never use Latin alphabet, English, or transliteration. Output ONLY the final Hebrew translation, without introductory or explanatory text."
        if target_lang == "he" else
        "You are a professional human translator from Hebrew to Spanish. Translate the following Hebrew text into natural, perfectly fluent Spanish (Castellano). Output ONLY the final Spanish translation using normal Spanish letters, without introductory or explanatory text or Hebrew letters."
    )
    data = json.dumps({
        "model": "qwen2.5:3b",
        "prompt": prompt,
        "system": system,
        "stream": True,
        "options": {"num_ctx": 512, "temperature": 0.1, "num_predict": 256}
    }).encode()

    req = urllib.request.Request("http://ollama-core:11434/api/generate", data=data, headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=60.0) as resp:
            for line in resp:
                if line:
                    chunk = json.loads(line.decode())
                    print(chunk.get("response", ""), end="", flush=True)
            print()
    except Exception as e:
        print("\nERR:", e)

if __name__ == "__main__":
    test_stream("Hola, ¿cómo estás hoy? Quiero saber si puedes escucharme bien.", "he")
    test_stream("שלום, מה שלומך היום? אני רוצה לדעת אם אתה שומע אותי טוב.", "es")
