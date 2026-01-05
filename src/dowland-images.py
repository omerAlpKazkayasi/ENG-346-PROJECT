import requests
import os
from tqdm import tqdm

TAXA = {
    "shiitake": 154679,       
    "istridye": 48494,         
    "aslan_yelesi": 1520823    
}

BASE_URL = "https://api.inaturalist.org/v1/observations"
PER_PAGE = 30
MAX_IMAGES = 300

for name, taxon_id in TAXA.items():
    print(f"\n{name} indiriliyor...")
    save_dir = f"data/raw/{name}"
    os.makedirs(save_dir, exist_ok=True)

    downloaded = 0
    page = 1

    while downloaded < MAX_IMAGES:
        params = {
            "taxon_id": taxon_id,
            "photos": "true",
            "page": page,
            "per_page": PER_PAGE
        }

        r = requests.get(BASE_URL, params=params, timeout=30)
        data = r.json()

        if not data.get("results"):
            print("→ sonuç yok, duruluyor")
            break

        for obs in data["results"]:
            for photo in obs.get("photos", []):
                if downloaded >= MAX_IMAGES:
                    break

                url = photo["url"].replace("square", "original")

                try:
                    img_data = requests.get(url, timeout=20).content
                except Exception:
                    continue

                with open(f"{save_dir}/{downloaded}.jpg", "wb") as f:
                    f.write(img_data)

                downloaded += 1
                print(f"indirildi: {name}/{downloaded}.jpg")

        page += 1

    print(f"→ {name}: toplam {downloaded} foto indirildi")