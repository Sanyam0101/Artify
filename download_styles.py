"""
Download public-domain painting images to use as built-in style presets.
Run once during setup: python download_styles.py
"""

import os
import urllib.request
from pathlib import Path

STYLES_DIR = Path(__file__).parent / 'static' / 'styles'
STYLES_DIR.mkdir(parents=True, exist_ok=True)

PRESETS = {
    "starry_night": "https://upload.wikimedia.org/wikipedia/commons/thumb/e/ea/Van_Gogh_-_Starry_Night_-_Google_Art_Project.jpg/1280px-Van_Gogh_-_Starry_Night_-_Google_Art_Project.jpg",
    "the_scream":   "https://upload.wikimedia.org/wikipedia/commons/thumb/c/c5/Edvard_Munch%2C_1893%2C_The_Scream%2C_oil%2C_tempera_and_pastel_on_cardboard%2C_91_x_73_cm%2C_National_Gallery_of_Norway.jpg/800px-Edvard_Munch%2C_1893%2C_The_Scream%2C_oil%2C_tempera_and_pastel_on_cardboard%2C_91_x_73_cm%2C_National_Gallery_of_Norway.jpg",
    "great_wave":   "https://upload.wikimedia.org/wikipedia/commons/thumb/a/a5/Tsunami_by_hokusai_19th_century.jpg/1280px-Tsunami_by_hokusai_19th_century.jpg",
    "kandinsky":    "https://upload.wikimedia.org/wikipedia/commons/thumb/b/b4/Vassily_Kandinsky%2C_1913_-_Composition_7.jpg/1280px-Vassily_Kandinsky%2C_1913_-_Composition_7.jpg",
    "mosaic":       "https://upload.wikimedia.org/wikipedia/commons/thumb/1/10/Fourier2_-_restoration.jpg/800px-Fourier2_-_restoration.jpg",
    "picasso":      "https://upload.wikimedia.org/wikipedia/en/4/4c/Les_Demoiselles_d%27Avignon.jpg",
}

def download_presets():
    headers = {'User-Agent': 'Mozilla/5.0 (compatible; StyleTransferSetup/1.0)'}
    for name, url in PRESETS.items():
        dest = STYLES_DIR / f'{name}.jpg'
        if dest.exists():
            print(f'  ✓ {name} already downloaded')
            continue
        print(f'  ↓ Downloading {name}…', end=' ', flush=True)
        try:
            req = urllib.request.Request(url, headers=headers)
            with urllib.request.urlopen(req, timeout=30) as resp:
                data = resp.read()
            dest.write_bytes(data)
            print(f'done ({len(data)//1024} KB)')
        except Exception as e:
            print(f'FAILED — {e}')

if __name__ == '__main__':
    print('Downloading style presets…')
    download_presets()
    print('Done.')
