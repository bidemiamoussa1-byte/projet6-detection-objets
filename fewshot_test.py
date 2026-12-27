import os, random
import cv2, torch, numpy as np
from PIL import Image
from torchvision import models

# Modèle pré-entraîné qui sert d'extracteur d'embeddings
weights = models.MobileNet_V3_Small_Weights.DEFAULT
model = models.mobilenet_v3_small(weights=weights)
model.classifier = torch.nn.Identity()   # on garde les features, pas la classification
model.eval()
prep = weights.transforms()

def embed(img_bgr):
    rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
    x = prep(Image.fromarray(rgb)).unsqueeze(0)
    with torch.no_grad():
        v = model(x)[0].numpy()
    return v / np.linalg.norm(v)

# Embeddings de toutes tes photos ORIGINALES (pas les augmentées)
data = {}
for cat in os.listdir("dataset"):
    d = os.path.join("dataset", cat)
    data[cat] = [embed(cv2.imread(os.path.join(d, f))) for f in os.listdir(d)]
    print(cat, len(data[cat]), "images")

# Test : avec k exemples par classe, combien d'images restantes sont bien reconnues ?
for k in [1, 3, 5]:
    accs = []
    for essai in range(10):
        proto, tests = {}, []
        for cat, embs in data.items():
            idx = list(range(len(embs)))
            random.shuffle(idx)
            sup, rest = idx[:k], idx[k:]
            m = np.mean([embs[i] for i in sup], axis=0)
            proto[cat] = m / np.linalg.norm(m)
            tests += [(embs[i], cat) for i in rest]
        ok = sum(max(proto, key=lambda c: e @ proto[c]) == vrai for e, vrai in tests)
        accs.append(ok / len(tests))
    print(f"k={k} exemple(s) par objet -> précision : {np.mean(accs) * 100:.1f}%")