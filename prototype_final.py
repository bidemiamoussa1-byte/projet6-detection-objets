"""Prototype du projet : YOLO trouve les objets, le few-shot leur donne un nom.

Utilisation :
    python prototype_final.py
N = enregistrer un nouvel objet (placé dans la zone centrale), ECHAP = quitter

Pour chaque image :
  1. YOLO donne les cadres des objets (on y ajoute la zone centrale,
     pour les objets que YOLO ne connaît pas)
  2. MobileNet transforme chaque morceau d'image en vecteur (embedding)
  3. on compare ce vecteur à ceux des objets connus : le plus proche gagne,
     si son score dépasse SEUIL
"""
import os, time
import cv2, torch, numpy as np
import onnxruntime as ort
from torchvision import models
from ultralytics import YOLO
from outils_cameras import choisir_camera

TAILLE = 320                        # taille d'image donnée à YOLO
SEUIL = 0.80                        # à ajuster en regardant les scores affichés
MAX_CADRES = 5                      # au-delà, on perdrait trop de FPS
FICHIER = "objets_ajoutes.npz"      # objets enregistrés avec N, gardés après fermeture

# Les deux réseaux sont au format ONNX, bien plus rapide que PyTorch sur processeur.
# La conversion n'est faite qu'une fois : ensuite le fichier .onnx existe déjà.
if not os.path.exists("yolov8n.onnx"):
    YOLO("yolov8n.pt").export(format="onnx", imgsz=TAILLE)
if not os.path.exists("mobilenet.onnx"):
    reseau = models.mobilenet_v3_small(weights=models.MobileNet_V3_Small_Weights.DEFAULT)
    reseau.classifier = torch.nn.Identity()     # on garde le vecteur, pas la classification
    reseau.eval()
    torch.onnx.export(reseau, torch.zeros(1, 3, 224, 224), "mobilenet.onnx", dynamo=False,
                      input_names=["x"], output_names=["v"],
                      dynamic_axes={"x": {0: "n"}, "v": {0: "n"}})      # n = nombre de morceaux

yolo = YOLO("yolov8n.onnx", task="detect")
options = ort.SessionOptions()
options.intra_op_num_threads = 1       # un seul thread : sinon il gêne YOLO
mobilenet = ort.InferenceSession("mobilenet.onnx", options, providers=["CPUExecutionProvider"])
MOYENNE = np.array([0.485, 0.456, 0.406], np.float32)     # normalisation d'ImageNet
ECART = np.array([0.229, 0.224, 0.225], np.float32)


def embeddings(morceaux):
    """Transforme une liste de morceaux d'image en vecteurs de longueur 1."""
    x = []
    for m in morceaux:
        m = cv2.resize(m, (224, 224), interpolation=cv2.INTER_AREA)
        x.append((cv2.cvtColor(m, cv2.COLOR_BGR2RGB) / 255 - MOYENNE) / ECART)
    x = np.array(x, np.float32).transpose(0, 3, 1, 2)
    v = mobilenet.run(None, {"x": x})[0]
    return v / np.linalg.norm(v, axis=1, keepdims=True)


def prototype(vecteurs):
    """Vecteur moyen d'un objet."""
    m = np.mean(vecteurs, axis=0)
    return m / np.linalg.norm(m)


def zone_centrale(image):
    h, w = image.shape[:2]
    return w // 4, h // 6, 3 * w // 4, 5 * h // 6


def trouver_cadres(image):
    """Liste de (cadre, nom donné par YOLO). La zone centrale a pour nom None."""
    r = yolo(image, imgsz=TAILLE, agnostic_nms=True, max_det=MAX_CADRES, verbose=False)[0]
    cadres = []
    for c, classe in zip(r.boxes.xyxy.int().tolist(), r.boxes.cls.int().tolist()):
        if c[2] - c[0] > 10 and c[3] - c[1] > 10:
            cadres.append((tuple(c), r.names[classe]))
    # Zone centrale : inutile si YOLO a déjà trouvé un objet au centre de l'image
    cx, cy = image.shape[1] // 2, image.shape[0] // 2
    if not any(x1 < cx < x2 and y1 < cy < y2 and nom != "person"
               for (x1, y1, x2, y2), nom in cadres):
        cadres.append((zone_centrale(image), None))
    return cadres


def decouper(image, cadre):
    x1, y1, x2, y2 = cadre
    return image[y1:y2, x1:x2]


def cadre_principal(image):
    """Le cadre de l'objet présenté au centre (celui de YOLO, sinon la zone centrale)."""
    cx, cy = image.shape[1] // 2, image.shape[0] // 2
    candidats = [c for c, nom in trouver_cadres(image)
                 if nom != "person" and c[0] < cx < c[2] and c[1] < cy < c[3]]
    return min(candidats, key=lambda c: (c[2] - c[0]) * (c[3] - c[1]))


def reconnaitre(vecteur, protos):
    if not protos:
        return None, 0.0
    nom = max(protos, key=lambda c: vecteur @ protos[c])
    score = float(vecteur @ protos[nom])
    return (nom if score >= SEUIL else None), score


def charger_objets():
    """Objets de dataset/ (10 photos réparties par objet) + objets ajoutés avec N."""
    protos = {}
    for cat in sorted(os.listdir("dataset")) if os.path.isdir("dataset") else []:
        dossier = os.path.join("dataset", cat)
        fichiers = sorted(os.listdir(dossier))
        fichiers = fichiers[::max(1, len(fichiers) // 10)]
        photos = [cv2.imread(os.path.join(dossier, f)) for f in fichiers]
        photos = [p for p in photos if p is not None]
        if photos:
            protos[cat] = prototype(embeddings([decouper(p, cadre_principal(p)) for p in photos]))
    if os.path.exists(FICHIER):
        with np.load(FICHIER) as f:
            protos.update({nom: f[nom] for nom in f.files})
    return protos


def enregistrer_objet(cap, protos):
    """Filme l'objet 15 fois, calcule son prototype et le sauvegarde."""
    nom = input("Nom du nouvel objet (dans ce terminal) : ").strip()
    if not nom:
        return
    print("Tourne l'objet dans la zone centrale...")
    vecteurs = []
    while len(vecteurs) < 15:
        ok, image = cap.read()
        if not ok:
            return
        cadre = cadre_principal(image)
        vecteurs.append(embeddings([decouper(image, cadre)])[0])
        cv2.rectangle(image, cadre[:2], cadre[2:], (0, 0, 255), 2)
        cv2.putText(image, f"ENREGISTREMENT {len(vecteurs)}/15", (20, 40),
                    cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 3)
        cv2.imshow("Prototype", image)
        cv2.waitKey(200)
    protos[nom] = prototype(vecteurs)

    ajoutes = {}
    if os.path.exists(FICHIER):
        with np.load(FICHIER) as f:
            ajoutes = {k: f[k] for k in f.files}
    ajoutes[nom] = protos[nom]
    np.savez(FICHIER, **ajoutes)
    print("Ajouté et sauvegardé :", nom)


def main():
    protos = charger_objets()
    print("Objets connus :", list(protos))
    cap = choisir_camera()
    fps, t_prec = 0.0, time.time()
    while True:
        ok, image = cap.read()
        if not ok:
            break
        cadres = trouver_cadres(image)
        vecteurs = embeddings([decouper(image, c) for c, _ in cadres])
        vue = image.copy()
        for (cadre, nom_yolo), v in zip(cadres, vecteurs):
            nom, score = reconnaitre(v, protos)
            # vert = objet de notre base, orange = connu de YOLO seulement, gris = inconnu
            if nom:
                texte, couleur = f"{nom} ({score:.2f})", (0, 255, 0)
            elif nom_yolo:
                texte, couleur = f"YOLO : {nom_yolo} ({score:.2f})", (0, 165, 255)
            else:
                texte, couleur = f"inconnu ({score:.2f})", (160, 160, 160)
            cv2.rectangle(vue, cadre[:2], cadre[2:], couleur, 2)
            cv2.putText(vue, texte, (cadre[0], max(20, cadre[1] - 8)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, couleur, 2)

        # FPS de la boucle complète, en moyenne glissante
        maintenant = time.time()
        fps = 0.9 * fps + 0.1 / max(maintenant - t_prec, 1e-6)
        t_prec = maintenant
        cv2.putText(vue, f"FPS : {fps:.1f} | N = nouvel objet | ECHAP = quitter", (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        cv2.imshow("Prototype", vue)
        touche = cv2.waitKey(1)
        if touche == 27:
            break
        if touche == ord("n"):
            enregistrer_objet(cap, protos)
            t_prec = time.time()
    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
