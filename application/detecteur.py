"""Partie « intelligence » de l'application, sans interface.

1. Notre YOLO (entraîné sur nos 6 objets) donne les cadres et les noms.
2. Few-shot, seulement si l'utilisateur a ajouté des objets : le YOLO général (COCO) et la
   zone centrale proposent des cadres, MobileNet transforme chacun en vecteur, et on le
   compare au vecteur moyen de chaque objet ajouté (reprise de prototype_final.py).
"""
import os
import cv2
import numpy as np
import onnxruntime as ort
from ultralytics import YOLO

ICI = os.path.dirname(os.path.abspath(__file__))
RACINE = os.path.dirname(ICI)
MODELES = os.path.join(ICI, "modeles")
OBJETS = os.path.join(ICI, "objets_ajoutes.npz")
TAILLE = 320
SEUIL_YOLO = 0.50       # confiance minimale de notre YOLO
SEUIL_AJOUT = 0.75      # ressemblance minimale avec un objet ajouté (compromis mesuré sur nos photos)
MOYENNE = np.array([0.485, 0.456, 0.406], np.float32)      # normalisation d'ImageNet
ECART = np.array([0.229, 0.224, 0.225], np.float32)


def lire_image(chemin):
    """cv2.imread ne lit pas les chemins avec accents sous Windows."""
    try:
        return cv2.imdecode(np.fromfile(chemin, np.uint8), cv2.IMREAD_COLOR)
    except (OSError, cv2.error):
        return None


def recouvrement(a, b):
    """IoU : surface commune / surface totale de deux cadres."""
    w = min(a[2], b[2]) - max(a[0], b[0])
    h = min(a[3], b[3]) - max(a[1], b[1])
    if w <= 0 or h <= 0:
        return 0.0
    aire = lambda c: (c[2] - c[0]) * (c[3] - c[1])
    return w * h / (aire(a) + aire(b) - w * h)


class Detecteur:
    def __init__(self):
        candidats = [os.path.join(MODELES, "nos_objets.onnx"),
                     os.path.join(RACINE, "entrainement", "yolo", "weights", "best.pt")]
        self.chemin = next((c for c in candidats if os.path.exists(c)), None)
        if self.chemin is None:
            raise FileNotFoundError("Modèle introuvable : lancer d'abord scripts/entrainer_yolo.py")
        self.yolo = YOLO(self.chemin, task="detect")
        self.general = YOLO(os.path.join(MODELES, "yolov8n.onnx"), task="detect")
        options = ort.SessionOptions()
        options.intra_op_num_threads = 2
        self.mobilenet = ort.InferenceSession(os.path.join(MODELES, "mobilenet.onnx"), options,
                                              providers=["CPUExecutionProvider"])
        self.ajoutes = {}
        if os.path.exists(OBJETS):
            with np.load(OBJETS) as f:
                self.ajoutes = {nom: f[nom] for nom in f.files}

    # ---------- few-shot ----------
    def vecteurs(self, image, cadres):
        x = []
        for x1, y1, x2, y2 in cadres:
            m = cv2.resize(image[y1:y2, x1:x2], (224, 224), interpolation=cv2.INTER_AREA)
            x.append((cv2.cvtColor(m, cv2.COLOR_BGR2RGB) / 255 - MOYENNE) / ECART)
        v = self.mobilenet.run(None, {"x": np.array(x, np.float32).transpose(0, 3, 1, 2)})[0]
        return v / np.linalg.norm(v, axis=1, keepdims=True)

    def propositions(self, image):
        """Cadres du YOLO général (sans les personnes) + zone centrale."""
        h, w = image.shape[:2]
        r = self.general(image, imgsz=TAILLE, agnostic_nms=True, max_det=5, verbose=False)[0]
        cadres = [tuple(c) for c, k in zip(r.boxes.xyxy.int().tolist(), r.boxes.cls.int().tolist())
                  if r.names[k] != "person" and c[2] - c[0] > 10 and c[3] - c[1] > 10]
        return cadres + [(w // 4, h // 6, 3 * w // 4, 5 * h // 6)]

    def cadre_presente(self, image):
        """Cadre de l'objet montré au centre de l'image."""
        cx, cy = image.shape[1] / 2, image.shape[0] / 2
        c = [c for c in self.propositions(image) if c[0] < cx < c[2] and c[1] < cy < c[3]]
        return min(c, key=lambda c: (c[2] - c[0]) * (c[3] - c[1]))

    def ajouter(self, nom, vecteurs):
        m = np.mean(vecteurs, axis=0)
        self.ajoutes = {**self.ajoutes, nom: m / np.linalg.norm(m)}
        np.savez(OBJETS, **self.ajoutes)

    def oublier(self, nom):
        self.ajoutes = {k: v for k, v in self.ajoutes.items() if k != nom}
        np.savez(OBJETS, **self.ajoutes)

    # ---------- détection ----------
    def detecter(self, image):
        """Liste de dictionnaires : nom, score, cadre, ajoute (True si objet few-shot)."""
        r = self.yolo(image, imgsz=TAILLE, conf=SEUIL_YOLO, agnostic_nms=True, verbose=False)[0]
        trouves = [dict(nom=r.names[int(k)], score=float(s), cadre=tuple(c), ajoute=False)
                   for c, k, s in zip(r.boxes.xyxy.int().tolist(), r.boxes.cls, r.boxes.conf)]
        ajoutes = self.ajoutes
        if not ajoutes:
            return trouves

        cadres = self.propositions(image)
        nouveaux = []
        for cadre, v in zip(cadres, self.vecteurs(image, cadres)):
            nom = max(ajoutes, key=lambda n: v @ ajoutes[n])
            score = float(v @ ajoutes[nom])
            if score >= SEUIL_AJOUT:
                nouveaux.append(dict(nom=nom, score=score, cadre=cadre, ajoute=True))
        for n in sorted(nouveaux, key=lambda d: -d["score"]):
            genants = [t for t in trouves if self._meme_objet(n["cadre"], t["cadre"])]
            # un objet ajouté ne remplace notre YOLO que si celui-ci hésite
            if any(t["ajoute"] or t["score"] >= 0.80 for t in genants):
                continue
            trouves = [t for t in trouves if t not in genants] + [n]
        return trouves

    @staticmethod
    def _meme_objet(a, b):
        centre = lambda c: ((c[0] + c[2]) / 2, (c[1] + c[3]) / 2)
        dedans = lambda p, c: c[0] < p[0] < c[2] and c[1] < p[1] < c[3]
        return recouvrement(a, b) > 0.4 or dedans(centre(b), a) or dedans(centre(a), b)
