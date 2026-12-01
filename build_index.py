import json
import struct
import time
from concurrent.futures import ThreadPoolExecutor
from io import BytesIO
import numpy as np
import requests
from PIL import Image
from ai_edge_litert.interpreter import Interpreter

MODEL_PATH = "mobilenet_v3_small.tflite"
OUT_BIN = "embeddings.bin"
OUT_INDEX = "embeddings_index.json"

def load_embedder():
    interpreter = Interpreter(model_path=MODEL_PATH)
    interpreter.allocate_tensors()
    in_det = interpreter.get_input_details()[0]
    out_det = interpreter.get_output_details()[0]
    shape = list(in_det["shape"])
    is_nchw = (len(shape) == 4 and shape[1] == 3)
    h, w = (int(shape[2]), int(shape[3])) if is_nchw else (int(shape[1]), int(shape[2]))
    return interpreter, in_det, out_det, (w, h), is_nchw

def embed_artwork(interpreter, in_det, out_det, size, is_nchw, img_bytes):
    img = Image.open(BytesIO(img_bytes)).convert("RGB")
    w, h = img.size
    art = img.crop((int(w * 0.10), int(h * 0.16), int(w * 0.90), int(h * 0.54)))
    art = art.resize(size, Image.Resampling.BILINEAR)
    arr = np.asarray(art, dtype=np.float32) / 255.0
    if is_nchw:
        arr = np.transpose(arr, (2, 0, 1))
    arr = np.expand_dims(arr, axis=0)
    interpreter.set_tensor(in_det["index"], arr)
    interpreter.invoke()
    vec = interpreter.get_tensor(out_det["index"])[0].astype(np.float32)
    norm = np.linalg.norm(vec)
    return (vec / norm) if norm > 0 else vec

def fetch_image(url):
    try:
        r = requests.get(url, timeout=10)
        return r.content if r.status_code == 200 else None
    except Exception:
        return None

def main():
    interpreter, in_det, out_det, size, is_nchw = load_embedder()
    index_entries, vectors = [], []

    for lang in ["en", "ja"]:
        sets_resp = requests.get(f"https://api.tcgdex.net/v2/{lang}/sets", timeout=15)
        if sets_resp.status_code != 200:
            continue
        for s in sets_resp.json():
            set_id = s.get("id")
            set_detail = requests.get(f"https://api.tcgdex.net/v2/{lang}/sets/{set_id}", timeout=15)
            if set_detail.status_code != 200:
                continue
            data = set_detail.json()
            cards = [c for c in data.get("cards", []) if c.get("image")]
            total = data.get("cardCount", {}).get("official", len(cards))
            set_name = data.get("name", set_id)
            set_code = data.get("abbreviation", {}).get("official", set_id.upper())

            with ThreadPoolExecutor(max_workers=16) as pool:
                imgs = list(pool.map(fetch_image, [f"{c['image']}/low.webp" for c in cards]))

            for card, img_bytes in zip(cards, imgs):
                if img_bytes is None:
                    img_bytes = fetch_image(f"{card['image']}/low.png")
                if img_bytes is None:
                    continue
                try:
                    vec = embed_artwork(interpreter, in_det, out_det, size, is_nchw, img_bytes)
                    local_id = str(card.get("localId", ""))
                    index_entries.append({
                        "cardId": f"tcgdex-{lang}-{card['id']}",
                        "name": card.get("name", ""),
                        "collectorNumber": f"{local_id}/{total}" if total else local_id,
                        "setName": set_name,
                        "setCode": set_code,
                        "game": "Pokemon",
                        "language": lang.upper(),
                        "imageUrl": f"{card['image']}/high.webp"
                    })
                    vectors.append(vec)
                except Exception:
                    continue
            print(f"[{lang.upper()}] {set_name}: {len(index_entries)} total cards indexed")
            time.sleep(0.05)

    dim = len(vectors[0])
    with open(OUT_BIN, "wb") as f:
        f.write(b"PRIX")
        f.write(struct.pack("<III", 1, len(vectors), dim))
        for v in vectors:
            f.write(v.tobytes())

    with open(OUT_INDEX, "w", encoding="utf-8") as f:
        json.dump(index_entries, f, ensure_ascii=False)

    print(f"DONE: {len(vectors)} cards saved.")

if __name__ == "__main__":
    main()
