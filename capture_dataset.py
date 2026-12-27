"""Prend des photos d'un objet pour la base d'images.

Utilisation :
    python capture_dataset.py bouteille          -> photos dans dataset/bouteille
    python capture_dataset.py bouteille test     -> photos dans test/bouteille
ESPACE = prendre une photo, ECHAP = quitter
"""
import os, sys
import cv2
from outils_cameras import choisir_camera

if len(sys.argv) < 2:
    raise SystemExit("Donne le nom de l'objet, ex : python capture_dataset.py bouteille")
categorie = sys.argv[1]
base = sys.argv[2] if len(sys.argv) > 2 else "dataset"
if base not in ("dataset", "test"):
    raise SystemExit("Le 2e mot doit être dataset ou test (la caméra se choisit ensuite)")

dossier = os.path.join(base, categorie)
os.makedirs(dossier, exist_ok=True)
n = len(os.listdir(dossier))

cap = choisir_camera()
while True:
    ok, image = cap.read()
    if not ok:
        break
    vue = image.copy()          # le texte est écrit sur une copie, pas sur la photo
    cv2.putText(vue, f"{base}/{categorie}: {n} | ESPACE=capturer ECHAP=quitter",
                (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
    cv2.imshow("Capture", vue)
    touche = cv2.waitKey(1)
    if touche == 32:
        while os.path.exists(os.path.join(dossier, f"{categorie}_{n:03d}.jpg")):
            n += 1              # ne jamais écraser une photo
        cv2.imwrite(os.path.join(dossier, f"{categorie}_{n:03d}.jpg"), image)
        n += 1
    elif touche == 27:
        break

cap.release()
cv2.destroyAllWindows()
