"""Construit la base d'images à partir des vidéos filmées au téléphone.

Utilisation (depuis le dossier TP IA) :
    pip install opencv-python numpy "rembg[cpu]"
    python scripts/preparer_base.py

Étapes :
  1. extraire des vidéos les images choisies (numéros dans selection.json)
  2. séparer l'objet du fond : le réseau IS-Net (bibliothèque rembg) donne à chaque
     pixel une probabilité d'appartenir à l'objet, et on garde celles au-dessus de SEUIL
  3. nettoyer le masque (traits fins : fentes de la table, câble)
  4. enregistrer l'image brute, le masque et l'image à fond noir
  5. répartir en entrainement / validation / test

Les images brutes ne sont pas retouchées : elles sont enregistrées telles que filmées.
"""
import csv, json, os
import cv2
import numpy as np

ICI = os.path.dirname(os.path.abspath(__file__))
RACINE = os.path.dirname(ICI)
VIDEOS = os.path.join(RACINE, "vidéo objet")
BASE = os.path.join(RACINE, "base_images")
CACHE = os.path.join(ICI, "masques_bruts")     # évite de refaire le détourage (3 s par image)
SEUIL = 0.5

# Les images voisines d'une vidéo se ressemblent. On les répartit donc par blocs de
# 4 images consécutives, et non au hasard une par une : 5 blocs sur 7 en entraînement.
TAILLE_BLOC = 4
ORDRE = ["entrainement", "entrainement", "validation", "entrainement",
         "entrainement", "test", "entrainement"]

_session = None


def lire(chemin, mode=cv2.IMREAD_COLOR):
    """cv2.imread ne lit pas les chemins avec accents sous Windows."""
    return cv2.imdecode(np.fromfile(chemin, np.uint8), mode)


def ecrire(chemin, image, options=()):
    os.makedirs(os.path.dirname(chemin), exist_ok=True)
    cv2.imencode(os.path.splitext(chemin)[1], image, list(options))[1].tofile(chemin)


def masque_brut(image, cle):
    """Masque 0/1 de l'objet, calculé une seule fois puis gardé dans CACHE."""
    global _session
    chemin = os.path.join(CACHE, cle + ".png")
    if not os.path.exists(chemin):
        from rembg import new_session, remove
        if _session is None:
            _session = new_session("isnet-general-use")
        m = remove(image, session=_session, only_mask=True, post_process_mask=True)
        ecrire(chemin, (m > SEUIL * 255).astype(np.uint8) * 255)
    return (lire(chemin, cv2.IMREAD_GRAYSCALE) > 127).astype(np.uint8)


def nettoyer(masque):
    """Enlève les traits fins et les petites taches, sans raboter l'objet."""
    ouvert = cv2.morphologyEx(masque, cv2.MORPH_OPEN,
                              cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7)))
    nb, zones, stats, _ = cv2.connectedComponentsWithStats(ouvert)
    if nb < 2:
        return masque
    aires = stats[1:, cv2.CC_STAT_AREA]
    gardees = [i + 1 for i, a in enumerate(aires) if a >= 0.08 * aires.max()]
    propre = np.isin(zones, gardees).astype(np.uint8)
    return cv2.dilate(propre, np.ones((5, 5), np.uint8)) & masque     # rend les bords d'origine


def main():
    with open(os.path.join(ICI, "selection.json"), encoding="utf-8") as f:
        selection = json.load(f)
    if os.path.isdir(BASE):
        raise SystemExit(f"{BASE} existe déjà : renomme-le ou supprime-le avant de relancer.")

    lignes = []
    for video, infos in selection.items():
        cap = cv2.VideoCapture(os.path.join(VIDEOS, video))
        voulues, images, i = set(infos["images"]), {}, 0
        while True:
            ok, image = cap.read()
            if not ok:
                break
            if i in voulues:
                images[i] = image
            i += 1
        cap.release()
        if len(images) != len(voulues):
            raise SystemExit(f"{video} : {len(images)} images lues sur {len(voulues)}")

        for rang, num in enumerate(sorted(images)):
            image, nom = images[num], f"{infos['prefixe']}_{num:04d}"
            masque = nettoyer(masque_brut(image, nom))
            groupe = ORDRE[(rang // TAILLE_BLOC) % len(ORDRE)]
            sous = os.path.join(groupe, infos["classe"], nom)
            ecrire(os.path.join(BASE, "brutes", sous + ".jpg"), image, (cv2.IMWRITE_JPEG_QUALITY, 95))
            ecrire(os.path.join(BASE, "fond_noir", sous + ".png"), image * masque[..., None])
            ecrire(os.path.join(BASE, "masques", sous + ".png"), masque * 255)
            x, y, w, h = cv2.boundingRect(masque)
            lignes.append([nom, infos["classe"], groupe, video, num, x, y, x + w, y + h,
                           image.shape[1], image.shape[0]])
        print(video, "->", infos["classe"], ":", len(images), "images")

    with open(os.path.join(BASE, "annotations.csv"), "w", newline="", encoding="utf-8") as f:
        e = csv.writer(f)
        e.writerow("nom classe groupe video image_video x1 y1 x2 y2 largeur hauteur".split())
        e.writerows(lignes)
    print("Total :", len(lignes), "images dans", BASE)


if __name__ == "__main__":
    main()
