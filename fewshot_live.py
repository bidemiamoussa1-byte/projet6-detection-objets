import os, time
import cv2, torch, numpy as np
from PIL import Image
from torchvision import models
from outils_cameras import choisir_camera

weights = models.MobileNet_V3_Small_Weights.DEFAULT
model = models.mobilenet_v3_small(weights=weights)
model.classifier = torch.nn.Identity()
model.eval()
prep = weights.transforms()
SEUIL = 0.80   # à ajuster en regardant le score affiché

def embed(img_bgr):
    rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
    x = prep(Image.fromarray(rgb)).unsqueeze(0)
    with torch.no_grad():
        v = model(x)[0].numpy()
    return v / np.linalg.norm(v)

def prototype(embs):
    m = np.mean(embs, axis=0)
    return m / np.linalg.norm(m)

# Départ : prototypes construits depuis ta base (10 images espacées par objet)
protos = {}
for cat in os.listdir("dataset"):
    d = os.path.join("dataset", cat)
    files = sorted(os.listdir(d))
    files = files[::max(1, len(files) // 10)]
    protos[cat] = prototype([embed(cv2.imread(os.path.join(d, f))) for f in files])
print("Objets connus :", list(protos))

cap = choisir_camera()
while True:
    ok, frame = cap.read()
    if not ok:
        break
    h, w = frame.shape[:2]
    x1, y1, x2, y2 = w // 4, h // 6, 3 * w // 4, 5 * h // 6   # zone centrale
    t0 = time.time()
    e = embed(frame[y1:y2, x1:x2])
    nom, score = "inconnu", 0.0
    if protos:
        best = max(protos, key=lambda c: e @ protos[c])
        score = float(e @ protos[best])
        if score >= SEUIL:
            nom = best
    fps = 1 / (time.time() - t0)

    cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
    cv2.putText(frame, f"{nom} ({score:.2f})  FPS:{fps:.1f}", (x1, y1 - 10),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
    cv2.putText(frame, "N = nouvel objet | ECHAP = quitter", (10, h - 15),
                cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1)
    cv2.imshow("Few-shot live", frame)

    k = cv2.waitKey(1)
    if k == 27:
        break
    if k == ord("n"):
        nouveau = input("Nom du nouvel objet (dans le terminal) : ").strip()
        print("Bouge l'objet dans la zone verte pendant l'enregistrement...")
        embs = []
        for _ in range(15):
            ok, f = cap.read()
            embs.append(embed(f[y1:y2, x1:x2]))
            cv2.putText(f, "ENREGISTREMENT...", (20, 40),
                        cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 3)
            cv2.imshow("Few-shot live", f)
            cv2.waitKey(200)
        protos[nouveau] = prototype(embs)
        print("Ajouté :", nouveau)

cap.release()
cv2.destroyAllWindows()