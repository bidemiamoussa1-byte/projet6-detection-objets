"""Transforme une vidéo filmée avec l'iPhone en photos pour la base de données.

Utilisation :
    python extraire_images_video.py videos/bouteille.mov bouteille            -> 40 photos dans dataset/bouteille
    python extraire_images_video.py videos/bouteille_test.mov bouteille test  -> 40 photos dans test/bouteille
    python extraire_images_video.py videos/bouteille.mov bouteille dataset 60 -> 60 photos

Le principe : une vidéo de 30 s contient environ 900 images, presque identiques
d'une image à la suivante. On en garde seulement 40, prises à intervalles
réguliers, pour avoir des vues variées de l'objet.
"""
import os, sys
import cv2

video, categorie = sys.argv[1], sys.argv[2]
destination = sys.argv[3] if len(sys.argv) > 3 else "dataset"     # "dataset" ou "test"
nb_voulues = int(sys.argv[4]) if len(sys.argv) > 4 else 40

dossier = os.path.join(destination, categorie)
os.makedirs(dossier, exist_ok=True)

cap = cv2.VideoCapture(video)
total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))      # nombre d'images dans la vidéo
if total <= 0:
    raise SystemExit("Vidéo illisible. Sur l'iPhone : Réglages > Appareil photo > Formats > Le plus compatible")

# Positions des images à garder, réparties sur toute la vidéo
# ex : 900 images, 40 voulues -> on garde 0, 22, 45, 67, ...
positions = [int(i * total / nb_voulues) for i in range(nb_voulues)]

n, gardees = 0, 0
for pos in positions:
    cap.set(cv2.CAP_PROP_POS_FRAMES, pos)            # on saute directement à cette image
    ok, image = cap.read()
    if not ok:
        continue

    # Réduction à 1280 px maximum : assez pour reconnaître, bien plus léger
    h, w = image.shape[:2]
    if max(h, w) > 1280:
        r = 1280 / max(h, w)
        image = cv2.resize(image, (int(w * r), int(h * r)))

    while os.path.exists(os.path.join(dossier, f"{categorie}_vid_{n:03d}.jpg")):
        n += 1                                        # ne jamais écraser une photo
    cv2.imwrite(os.path.join(dossier, f"{categorie}_vid_{n:03d}.jpg"), image)
    gardees += 1

cap.release()
print(gardees, "photos extraites de", video, "->", dossier)
