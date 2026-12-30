"""Entraîne YOLOv8n sur les objets de base_images, puis le teste.

Utilisation (après preparer_base.py) :
    pip install ultralytics
    python scripts/entrainer_yolo.py
    python scripts/entrainer_yolo.py reprendre     (si l'entraînement a été coupé)

On part de yolov8n.pt, déjà entraîné par Ultralytics sur COCO (transfert d'apprentissage).
Entraînement et validation : photos brutes + photos à fond noir.
Test : mesuré séparément sur les brutes et sur les fonds noirs.
Résultats (courbes, matrices de confusion, poids) : dossier entrainement/
"""
import csv, json, os, shutil, sys
from ultralytics import YOLO, settings

RACINE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
BASE = os.path.join(RACINE, "base_images")
SORTIE = os.path.join(RACINE, "entrainement")
DONNEES = os.path.join(SORTIE, "donnees")
with open(os.path.join(BASE, "annotations.csv"), encoding="utf-8") as _f:
    CLASSES = sorted({r["classe"] for r in csv.DictReader(_f)})      # casque, ecouteurs, gourde...
TAILLE = 320            # même taille d'image que le prototype temps réel
EPOQUES = 60


def preparer():
    """Range les images et les cadres au format YOLO : classe cx cy largeur hauteur (entre 0 et 1)."""
    if os.path.isdir(DONNEES):
        shutil.rmtree(DONNEES)
    with open(os.path.join(BASE, "annotations.csv"), encoding="utf-8") as f:
        lignes = list(csv.DictReader(f))
    for r in lignes:
        x1, y1, x2, y2, w, h = (int(r[k]) for k in "x1 y1 x2 y2 largeur hauteur".split())
        cadre = f"{CLASSES.index(r['classe'])} {(x1+x2)/2/w:.6f} {(y1+y2)/2/h:.6f} {(x2-x1)/w:.6f} {(y2-y1)/h:.6f}\n"
        for version, ext in (("brutes", ".jpg"), ("fond_noir", ".png")):
            groupe = r["groupe"] if r["groupe"] != "test" else f"test_{version}"
            nom = f"{r['nom']}_{version}"
            for d in ("images", "labels"):
                os.makedirs(os.path.join(DONNEES, d, groupe), exist_ok=True)
            shutil.copy(os.path.join(BASE, version, r["groupe"], r["classe"], r["nom"] + ext),
                        os.path.join(DONNEES, "images", groupe, nom + ext))
            with open(os.path.join(DONNEES, "labels", groupe, nom + ".txt"), "w") as f:
                f.write(cadre)
    for version in ("brutes", "fond_noir"):
        with open(os.path.join(DONNEES, f"{version}.yaml"), "w", encoding="utf-8") as f:
            f.write(f"path: {json.dumps(DONNEES, ensure_ascii=False)}\ntrain: images/entrainement\n"
                    f"val: images/validation\ntest: images/test_{version}\nnames: {json.dumps(CLASSES)}\n")


def main():
    settings.update({"sync": False})      # pas d'envoi de statistiques à Ultralytics
    dernier = os.path.join(SORTIE, "yolo", "weights", "last.pt")
    if "reprendre" in sys.argv:           # après une coupure : on repart de la dernière époque
        YOLO(dernier).train(resume=True)
    else:
        preparer()
        modele = YOLO(os.path.join(RACINE, "scripts", "yolov8n.pt"))
        modele.train(data=os.path.join(DONNEES, "brutes.yaml"), epochs=EPOQUES, patience=20, imgsz=TAILLE,
                     batch=16, device="cpu", workers=2, seed=0, project=SORTIE, name="yolo", exist_ok=True)

    modele = YOLO(os.path.join(SORTIE, "yolo", "weights", "best.pt"))
    bilan = {}
    for version in ("brutes", "fond_noir"):
        m = modele.val(data=os.path.join(DONNEES, f"{version}.yaml"), split="test", imgsz=TAILLE,
                       device="cpu", workers=0, project=SORTIE, name=f"test_{version}", exist_ok=True)
        bilan[version] = {"precision": m.box.mp, "rappel": m.box.mr, "mAP50": m.box.map50, "mAP50-95": m.box.map,
                          "mAP50-95 par classe": {CLASSES[c]: float(m.box.maps[c]) for c in m.box.ap_class_index}}
    with open(os.path.join(SORTIE, "resultats_test.json"), "w", encoding="utf-8") as f:
        json.dump(bilan, f, indent=2, ensure_ascii=False, default=float)
    print(json.dumps(bilan, indent=2, ensure_ascii=False, default=float))


if __name__ == "__main__":
    main()
