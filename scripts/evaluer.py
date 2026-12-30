"""Mesures du rapport : robustesse, vitesse, few-shot. À lancer après entrainer_yolo.py.

    python scripts/evaluer.py          (résultats : entrainement/mesures.json)

Installe aussi le modèle entraîné dans l'application (application/modeles/nos_objets.onnx).
"""
import csv, glob, json, os, random, shutil, sys, time
import cv2
import numpy as np
from ultralytics import YOLO

RACINE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(RACINE, "application"))
import detecteur as D

BASE = os.path.join(RACINE, "base_images")
SORTIE = os.path.join(RACINE, "entrainement")
ESSAI = "essai" in sys.argv            # essai rapide sur quelques images


# ---------- 1. robustesse ----------
def rotation(image, masque, angle):
    h, w = masque.shape
    M = cv2.getRotationMatrix2D((w / 2, h / 2), angle, 1)
    c, s = abs(M[0, 0]), abs(M[0, 1])
    W, H = int(h * s + w * c), int(h * c + w * s)      # agrandit pour ne rien couper
    M[0, 2] += W / 2 - w / 2
    M[1, 2] += H / 2 - h / 2
    return (cv2.warpAffine(image, M, (W, H), borderMode=cv2.BORDER_REPLICATE),
            cv2.warpAffine(masque, M, (W, H), flags=cv2.INTER_NEAREST))


def eloigner(image, masque):
    h, w = masque.shape
    b, gris = (h // 2, h - h // 2, w // 2, w - w // 2), (114, 114, 114)
    return (cv2.copyMakeBorder(image, *b, cv2.BORDER_CONSTANT, value=gris),
            cv2.copyMakeBorder(masque, *b, cv2.BORDER_CONSTANT, value=0))


def cacher(image, masque, part):
    """Cache une partie (en largeur) du cadre de l'objet avec un rectangle gris."""
    x, y, w, h = cv2.boundingRect(masque)
    out = image.copy()
    out[y:y + h, x:x + int(w * part)] = 114
    return out, masque


def bruit(image, masque):
    b = np.random.default_rng(0).normal(0, 25, image.shape)
    return np.clip(image + b, 0, 255).astype(np.uint8), masque


PERTURBATIONS = {
    "aucune": lambda i, m: (i, m),
    "sombre (luminosité x 0,4)": lambda i, m: (cv2.convertScaleAbs(i, alpha=0.4), m),
    "très clair (luminosité x 1,6)": lambda i, m: (cv2.convertScaleAbs(i, alpha=1.6), m),
    "flou (noyau 15 x 15)": lambda i, m: (cv2.GaussianBlur(i, (15, 15), 0), m),
    "bruit (écart-type 25)": bruit,
    "rotation 45°": lambda i, m: rotation(i, m, 45),
    "rotation 90°": lambda i, m: rotation(i, m, 90),
    "objet deux fois plus loin": eloigner,
    "quart de l'objet caché": lambda i, m: cacher(i, m, 0.25),
    "moitié de l'objet cachée": lambda i, m: cacher(i, m, 0.50),
}


def robustesse(modele, tests):
    res = {}
    for nom, f in PERTURBATIONS.items():
        justes, faux = 0, 0
        for r, image, masque in tests:
            im, m = f(image, masque)
            x, y, w, h = cv2.boundingRect(m)
            p = modele(im, imgsz=D.TAILLE, conf=D.SEUIL_YOLO, agnostic_nms=True, verbose=False)[0]
            trouve = [(p.names[int(k)], c) for c, k in zip(p.boxes.xyxy.tolist(), p.boxes.cls)]
            ok = any(n == r["classe"] and D.recouvrement(c, (x, y, x + w, y + h)) >= 0.5 for n, c in trouve)
            justes += ok
            faux += any(n != r["classe"] for n, _ in trouve)
        res[nom] = {"justes": justes, "avec_erreur_de_classe": faux, "total": len(tests)}
        print(nom, res[nom])
    return res


# ---------- 2. vitesse ----------
def vitesse(modele_pt, d):
    # images de la base, lues à l'avance : on ne mesure que le calcul du réseau
    fichiers = sorted(glob.glob(os.path.join(BASE, "brutes", "*", "*", "*.jpg")))[:40 if ESSAI else 200]
    images = [D.lire_image(x) for x in fichiers]

    def fps(f):
        for i in images[:10]:
            f(i)
        t = time.perf_counter()
        for i in images:
            f(i)
        return len(images) / (time.perf_counter() - t)

    pytorch = lambda i: modele_pt(i, imgsz=D.TAILLE, device="cpu", verbose=False)
    res = {"YOLO PyTorch": fps(pytorch)}
    d.ajoutes = {}
    res["YOLO ONNX"] = fps(d.detecter)
    d.ajoutes = {"test": np.ones(576, np.float32) / 24}
    res["YOLO ONNX + few-shot"] = fps(d.detecter)
    d.ajoutes = {}
    print(res)
    return res


# ---------- 3. few-shot ----------
def few_shot(d):
    """Chaque objet est traité comme nouveau : k exemples pris en entraînement, essais sur validation + test."""
    vect = {}
    for groupe in ("entrainement", "eval"):
        for c in sorted(os.listdir(os.path.join(BASE, "brutes", "test"))):
            dossiers = ["entrainement"] if groupe == "entrainement" else ["validation", "test"]
            f = [x for g in dossiers for x in sorted(glob.glob(os.path.join(BASE, "brutes", g, c, "*")))]
            im = [D.lire_image(x) for x in (f[:12] if ESSAI else f)]
            vect[groupe, c] = np.array([d.vecteurs(i, [d.cadre_presente(i)])[0] for i in im])
    classes = sorted({c for _, c in vect})
    alea, res = random.Random(0), {"precision_par_k": {}, "seuils": {}}
    for k in (1, 3, 5, 10):
        scores, sim_ok, sim_autres = [], [], []
        for _ in range(20):
            P = []
            for c in classes:
                v = vect["entrainement", c]
                m = v[alea.sample(range(len(v)), k)].mean(0)
                P.append(m / np.linalg.norm(m))
            P, justes, total = np.array(P), 0, 0
            for i, c in enumerate(classes):
                s = vect["eval", c] @ P.T
                justes += int((s.argmax(1) == i).sum())
                total += len(s)
                sim_ok += list(s[:, i])
                sim_autres += list(np.delete(s, i, 1).ravel())
            scores.append(justes / total)
        res["precision_par_k"][k] = float(np.mean(scores))
        if k == 10:
            for t in (0.60, 0.65, 0.70, 0.75, 0.80, 0.85):
                res["seuils"][t] = {"reconnus": float(np.mean(np.array(sim_ok) >= t)),
                                    "fausses_alertes": float(np.mean(np.array(sim_autres) >= t))}
    print(json.dumps(res, indent=1))
    return res


def main():
    best = os.path.join(SORTIE, "yolo", "weights", "best.pt")
    pt = YOLO(best)
    if not ESSAI:                       # version accélérée pour l'application
        onnx = YOLO(best).export(format="onnx", imgsz=D.TAILLE)
        shutil.copy(onnx, os.path.join(D.MODELES, "nos_objets.onnx"))
    D.OBJETS = os.path.join(SORTIE, "objets_evaluation.npz")      # ne touche pas aux objets de l'utilisateur
    d = D.Detecteur()

    with open(os.path.join(BASE, "annotations.csv"), encoding="utf-8") as f:
        lignes = [r for r in csv.DictReader(f) if r["groupe"] == "test"]
    tests = [(r, *(D.lire_image(os.path.join(BASE, v, "test", r["classe"], r["nom"] + e))
                   for v, e in (("brutes", ".jpg"), ("masques", ".png")))) for r in (lignes[::8] if ESSAI else lignes)]
    tests = [(r, i, (m[..., 0] > 127).astype(np.uint8)) for r, i, m in tests]
    bilan = {"modele": d.chemin, "robustesse": robustesse(pt, tests), "fps": vitesse(pt, d), "few_shot": few_shot(d)}
    if not ESSAI:
        with open(os.path.join(SORTIE, "mesures.json"), "w", encoding="utf-8") as f:
            json.dump(bilan, f, indent=2, ensure_ascii=False)


if __name__ == "__main__":
    main()
