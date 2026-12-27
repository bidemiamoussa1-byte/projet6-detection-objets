import cv2, os, random
import numpy as np

NB_VARIANTES = 5

def luminosite(img):
    # change la valeur de tous les pixels (plus clair ou plus sombre)
    return cv2.convertScaleAbs(img, alpha=1, beta=random.randint(-60, 60))

def rotation(img):
    h, w = img.shape[:2]
    M = cv2.getRotationMatrix2D((w / 2, h / 2), random.randint(-25, 25), 1)
    return cv2.warpAffine(img, M, (w, h))

def flou(img):
    return cv2.GaussianBlur(img, (random.choice([5, 9, 13]),) * 2, 0)

def bruit(img):
    b = np.random.normal(0, 20, img.shape)
    return np.clip(img + b, 0, 255).astype(np.uint8)

def occlusion(img):
    # cache une zone avec un rectangle noir
    h, w = img.shape[:2]
    x, y = random.randint(0, w // 2), random.randint(0, h // 2)
    out = img.copy()
    cv2.rectangle(out, (x, y), (x + w // 4, y + h // 4), (0, 0, 0), -1)
    return out

def miroir(img):
    return cv2.flip(img, 1)

TRANSFORMS = [luminosite, rotation, flou, bruit, occlusion, miroir]

for cat in os.listdir("dataset"):
    src = os.path.join("dataset", cat)
    dst = os.path.join("dataset_aug", cat)
    os.makedirs(dst, exist_ok=True)
    for nom in os.listdir(src):
        img = cv2.imread(os.path.join(src, nom))
        cv2.imwrite(os.path.join(dst, nom), img)        # on garde l'originale
        for i in range(NB_VARIANTES):
            t = random.sample(TRANSFORMS, 2)            # 2 transformations au hasard
            v = img
            for f in t:
                v = f(v)
            cv2.imwrite(os.path.join(dst, f"{nom[:-4]}_aug{i}.jpg"), v)
    print(cat, "terminé")