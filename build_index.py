import gzip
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

HEADERS = {
    "User-Agent": "PocketRelicVisualIndexBuilder/1.0 (https://github.com/avigil1993-cell/pocketrelic-visual-index)",
    "Accept": "application/json;q=0.9,*/*;q=0.8",
}

def load_embedder():
    interpreter = Interpreter(model_path=MODEL_PATH)
    interpreter.allocate_tensors()
    in_det = interpreter.get_input_details()[0]
    out_det = interpreter.get_output_details()[0]
    shape = list(in_det["shape"])
    is_nchw = (len(shape) == 4 and shape[1] == 3)
    h, w = (int(shape[2]), int(shape[3])) if is_nchw else (int(shape[1]), int(shape[2]))
    print(f"Model loaded -> shape={shape} nchw={is_nchw} size=({w},{h}) dtype={in_det['dtype']}")
    return interpreter, in_det, out_det, (w, h), is_nchw

def embed_artwork(interpreter, in_det, out_det, size, is_nchw, img_bytes, crop_box):
    img = Image.open(BytesIO(img_bytes)).convert("RGB")
    w, h = img.size
    x1, y1, x2, y2 = crop_box
    art = img.crop((int(w * x1), int(h * y1), int(w * x2), int(h * y2)))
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

def fetch_bytes(url):
    try:
        r = requests.get(url, headers=HEADERS, timeout=12)
        return r.content if r.status_code == 200 else None
    except Exception:
        return None

def index_pokemon(interpreter, in_det, out_det, size, is_nchw, index_entries, vectors):
    # Pokemon illustration box: (10%..90% X, 16%..54% Y)
    crop_box = (0.10, 0.16, 0.90, 0.54)
    for lang in ["en", "ja"]:
        sets_resp = requests.get(f"https://api.tcgdex.net/v2/{lang}/sets", headers=HEADERS, timeout=15)
        if sets_resp.status_code != 200:
            continue
        for s in sets_resp.json():
            set_id = s.get("id")
            set_detail = requests.get(f"https://api.tcgdex.net/v2/{lang}/sets/{set_id}", headers=HEADERS, timeout=15)
            if set_detail.status_code != 200:
                continue
            data = set_detail.json()
            cards = [c for c in data.get("cards", []) if c.get("image")]
            total = data.get("cardCount", {}).get("official", len(cards))
            set_name = data.get("name", set_id)
            set_code = data.get("abbreviation", {}).get("official", set_id.upper())

            with ThreadPoolExecutor(max_workers=16) as pool:
                imgs = list(pool.map(fetch_bytes, [f"{c['image']}/low.webp" for c in cards]))

            for card, img_bytes in zip(cards, imgs):
                if img_bytes is None:
                    img_bytes = fetch_bytes(f"{card['image']}/low.png")
                if img_bytes is None:
                    continue
                try:
                    vec = embed_artwork(interpreter, in_det, out_det, size, is_nchw, img_bytes, crop_box)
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
            print(f"[Pokemon-{lang.upper()}] {set_name}: {len(index_entries)} total cards")
            time.sleep(0.05)

def index_magic(interpreter, in_det, out_det, size, is_nchw, index_entries, vectors):
    # MTG standard illustration box: (8%..92% X, 11%..55% Y)
    crop_box = (0.08, 0.11, 0.92, 0.55)
    print("[Magic] Fetching Scryfall unique_artwork bulk manifest...")
    bulk_meta = requests.get("https://api.scryfall.com/bulk-data/unique-artwork", headers=HEADERS, timeout=15)
    if bulk_meta.status_code != 200:
        print(f"[Magic] Failed to fetch bulk manifest: HTTP {bulk_meta.status_code}")
        return

    download_uri = bulk_meta.json().get("download_uri")
    if not download_uri:
        return

    print(f"[Magic] Downloading unique_artwork JSON from {download_uri}...")
    raw_resp = requests.get(download_uri, headers=HEADERS, timeout=60)
    if raw_resp.status_code != 200:
        print(f"[Magic] Bulk download failed: HTTP {raw_resp.status_code}")
        return

    content = raw_resp.content
    if content[:2] == b"\x1f\x8b":
        content = gzip.decompress(content)
    all_cards = json.loads(content.decode("utf-8"))

    # Filter out tokens, art series, and cards without normal images
    valid_cards = []
    for c in all_cards:
        if c.get("layout") in {"token", "double_faced_token", "emblem", "art_series"}:
            continue
        if c.get("digital"):
            continue
        img_uris = c.get("image_uris") or (c.get("card_faces", [{}])[0].get("image_uris") if c.get("card_faces") else None)
        if not img_uris or not img_uris.get("small"):
            continue
        valid_cards.append((c, img_uris))

    print(f"[Magic] Embedding {len(valid_cards)} unique MTG artworks...")
    batch_size = 64
    for i in range(0, len(valid_cards), batch_size):
        batch = valid_cards[i:i + batch_size]
        # Respect Scryfall's 50-100ms rate limit guideline via controlled concurrency + pause
        with ThreadPoolExecutor(max_workers=8) as pool:
            imgs = list(pool.map(fetch_bytes, [uris["small"] for _, uris in batch]))

        for (c, uris), img_bytes in zip(batch, imgs):
            if img_bytes is None:
                continue
            try:
                vec = embed_artwork(interpreter, in_det, out_det, size, is_nchw, img_bytes, crop_box)
                index_entries.append({
                    "cardId": f"scryfall-{c['id']}",
                    "name": c.get("name", ""),
                    "collectorNumber": str(c.get("collector_number", "")),
                    "setName": c.get("set_name", ""),
                    "setCode": str(c.get("set", "")).upper(),
                    "game": "Magic",
                    "language": str(c.get("lang", "en")).upper(),
                    "imageUrl": uris.get("normal") or uris.get("large") or uris.get("small")
                })
                vectors.append(vec)
            except Exception:
                continue

        if (i // batch_size) % 25 == 0:
            print(f"[Magic] Progress: {i + len(batch)}/{len(valid_cards)} | {len(index_entries)} total cards")
        time.sleep(0.15)

def index_one_piece(interpreter, in_det, out_det, size, is_nchw, index_entries, vectors):
    # One Piece full-character illustration crop: (8%..92% X, 12%..68% Y)
    crop_box = (0.08, 0.12, 0.92, 0.68)
    endpoints = [
        "https://optcgapi.com/api/allSetCards/",
        "https://optcgapi.com/api/allSTCards/",
    ]
    seen_ids = set()
    for ep in endpoints:
        print(f"[One Piece] Fetching {ep}...")
        resp = requests.get(ep, headers=HEADERS, timeout=20)
        if resp.status_code != 200:
            print(f"[One Piece] Skipped {ep}: HTTP {resp.status_code}")
            continue

        cards = resp.json()
        unique_cards = []
        for c in cards:
            cid = c.get("card_set_id") or c.get("card_id")
            img_url = c.get("card_image")
            if not cid or not img_url or cid in seen_ids:
                continue
            seen_ids.add(cid)
            unique_cards.append((cid, c, img_url))

        with ThreadPoolExecutor(max_workers=12) as pool:
            imgs = list(pool.map(fetch_bytes, [u for _, _, u in unique_cards]))

        for (cid, c, img_url), img_bytes in zip(unique_cards, imgs):
            if img_bytes is None:
                continue
            try:
                vec = embed_artwork(interpreter, in_det, out_det, size, is_nchw, img_bytes, crop_box)
                set_code = cid.split("-")[0] if "-" in cid else str(c.get("set_id", "")).upper()
                index_entries.append({
                    "cardId": f"optcg-{cid}",
                    "name": c.get("card_name", ""),
                    "collectorNumber": cid,
                    "setName": c.get("set_name", set_code),
                    "setCode": set_code,
                    "game": "One Piece",
                    "language": "EN",
                    "imageUrl": img_url
                })
                vectors.append(vec)
            except Exception:
                continue
        print(f"[One Piece] Indexed {len(seen_ids)} One Piece cards ({len(index_entries)} total cards)")

def main():
    interpreter, in_det, out_det, size, is_nchw = load_embedder()
    index_entries, vectors = [], []

    index_pokemon(interpreter, in_det, out_det, size, is_nchw, index_entries, vectors)
    index_magic(interpreter, in_det, out_det, size, is_nchw, index_entries, vectors)
    index_one_piece(interpreter, in_det, out_det, size, is_nchw, index_entries, vectors)

    if not vectors:
        raise RuntimeError("No vectors generated across Pokemon, Magic, or One Piece.")

    dim = len(vectors[0])
    with open(OUT_BIN, "wb") as f:
        f.write(b"PRIX")
        f.write(struct.pack("<III", 1, len(vectors), dim))
        for v in vectors:
            f.write(v.tobytes())

    with open(OUT_INDEX, "w", encoding="utf-8") as f:
        json.dump(index_entries, f, ensure_ascii=False)

    print(f"DONE: {len(vectors)} total cards (Pokemon + Magic + One Piece) saved.")

if __name__ == "__main__":
    main()
