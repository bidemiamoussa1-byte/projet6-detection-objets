"""Importe les photos du téléphone (copiées sur le PC) dans dataset/ ou test/.

Utilisation :
    python importer_photos.py "C:/Users/REEVE/Pictures/tel_bouteille" bouteille
    python importer_photos.py "C:/Users/REEVE/Pictures/tel_bouteille" bouteille test

Ce que fait le script pour chaque photo :
  1. la tourne dans le bon sens (les téléphones notent l'orientation à part, dans l'EXIF)
  2. la réduit à 1280 px maximum (les photos du téléphone sont énormes et ralentiraient tout)
  3. l'enregistre en JPG avec un nom clair : bouteille_tel_000.jpg
Les fichiers qui ne sont pas des images sont ignorés.
"""
import os, sys
from PIL import Image, ImageOps

try:                                  # photos iPhone (.HEIC) : seulement si pillow-heif est installé
    from pillow_heif import register_heif_opener
    register_heif_opener()
except ImportError:
    pass

source, categorie = sys.argv[1], sys.argv[2]
destination = sys.argv[3] if len(sys.argv) > 3 else "dataset"
dossier = os.path.join(destination, categorie)
os.makedirs(dossier, exist_ok=True)

n = 0
importees, ignorees = 0, []
for nom in sorted(os.listdir(source)):
    try:
        img = Image.open(os.path.join(source, nom))
        img = ImageOps.exif_transpose(img).convert("RGB")
    except Exception:
        ignorees.append(nom)
        continue
    img.thumbnail((1280, 1280))                       # garde les proportions
    while os.path.exists(os.path.join(dossier, f"{categorie}_tel_{n:03d}.jpg")):
        n += 1                                        # ne jamais écraser une photo
    img.save(os.path.join(dossier, f"{categorie}_tel_{n:03d}.jpg"), quality=92)
    importees += 1

print(importees, "photos importées dans", dossier)
if ignorees:
    print("Ignorés (pas des images ou format non lu) :", ", ".join(ignorees))
