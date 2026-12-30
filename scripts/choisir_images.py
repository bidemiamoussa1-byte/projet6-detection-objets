"""Étape 1 : choisit les images à garder dans les vidéos.

    python scripts/choisir_images.py              propose des images (la plus nette de chaque intervalle)
    python scripts/choisir_images.py casque       ne traite que les vidéos dont le nom commence par « casque »

Les vidéos vont dans le dossier « vidéo objet ». Le nom du fichier donne le nom de l'objet :
« tasse.mp4 » -> tasse ; « tasse 1.mp4 » et « tasse 2.mp4 » -> deux vidéos du même objet, tasse.

Résultat : scripts/selection.json (numéros gardés) et le dossier planches/ (images avec leur numéro).
Regarder les planches, puis effacer dans selection.json le numéro des mauvaises images.
"""
import json, os, re, sys, unicodedata
import cv2
import numpy as np

ICI = os.path.dirname(os.path.abspath(__file__))
RACINE = os.path.dirname(ICI)
VIDEOS = os.path.join(RACINE, "vidéo objet")
PLANCHES = os.path.join(RACINE, "planches")
SELECTION = os.path.join(ICI, "selection.json")
PAR_VIDEO = 60          # nombre d'images proposées par vidéo


def simple(texte):
    """Sans accent, en minuscules : « Écouteurs » -> « ecouteurs »."""
    t = unicodedata.normalize("NFD", texte.lower())
    return re.sub(r"[^a-z0-9]+", "_", "".join(c for c in t if unicodedata.category(c) != "Mn")).strip("_")


def plus_nettes(chemin):
    """Découpe la vidéo en intervalles et garde l'image la plus nette de chacun."""
    cap = cv2.VideoCapture(chemin)
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    meilleures, i = {}, 0
    while True:
        ok, image = cap.read()
        if not ok:
            break
        # variance du laplacien : plus il y a de bords francs, plus l'image est nette
        nettete = cv2.Laplacian(cv2.cvtColor(image, cv2.COLOR_BGR2GRAY), cv2.CV_64F).var()
        case = min(i * PAR_VIDEO // max(total, 1), PAR_VIDEO - 1)
        if case not in meilleures or nettete > meilleures[case][0]:
            meilleures[case] = (nettete, i, image)
        i += 1
    cap.release()
    return [(num, image) for _, num, image in (meilleures[c] for c in sorted(meilleures))]


def planche(images, chemin, colonnes=10, cote=150):
    lignes = -(-len(images) // colonnes)
    fond = np.zeros((lignes * (cote + 22), colonnes * cote, 3), np.uint8)
    for k, (num, image) in enumerate(images):
        r = cote / max(image.shape[:2])
        petite = cv2.resize(image, None, fx=r, fy=r)
        x, y = k % colonnes * cote, k // colonnes * (cote + 22)
        fond[y:y + petite.shape[0], x:x + petite.shape[1]] = petite[:cote, :cote]
        cv2.putText(fond, str(num), (x + 4, y + cote + 16), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
    cv2.imencode(".jpg", fond)[1].tofile(chemin)


def main():
    debut = simple(sys.argv[1]) if len(sys.argv) > 1 else ""
    videos = [v for v in sorted(os.listdir(VIDEOS)) if v.lower().endswith((".mp4", ".mov", ".avi", ".mkv"))
              and simple(v).startswith(debut)] if os.path.isdir(VIDEOS) else []
    if not videos:
        raise SystemExit(f"Aucune vidéo trouvée dans {VIDEOS}")
    selection = {}
    if os.path.exists(SELECTION):
        with open(SELECTION, encoding="utf-8") as f:
            ancienne = json.load(f)
        # on garde le tri déjà fait pour les vidéos toujours présentes
        selection = {v: i for v, i in ancienne.items() if os.path.exists(os.path.join(VIDEOS, v))}
        if selection != ancienne:
            os.replace(SELECTION, SELECTION.replace(".json", "_ancienne.json"))
    os.makedirs(PLANCHES, exist_ok=True)
    for video in videos:
        if video in selection:
            print(video, ": déjà dans selection.json, non modifiée")
            continue
        prefixe = simple(os.path.splitext(video)[0])
        classe = re.sub(r"_?\d+$", "", prefixe) or prefixe
        images = plus_nettes(os.path.join(VIDEOS, video))
        selection[video] = {"classe": classe, "prefixe": prefixe, "images": [n for n, _ in images]}
        planche(images, os.path.join(PLANCHES, prefixe + ".jpg"))
        print(video, "-> objet :", classe, ",", len(images), "images")
    texte = json.dumps(selection, indent=1, ensure_ascii=False)
    # une vidéo = une seule ligne de numéros, plus facile à corriger à la main
    texte = re.sub(r"\[[\d,\s]*\]", lambda m: "[" + ", ".join(re.findall(r"\d+", m[0])) + "]", texte)
    with open(SELECTION, "w", encoding="utf-8") as f:
        f.write(texte + "\n")
    print("Regarde les planches dans", PLANCHES)


if __name__ == "__main__":
    main()
