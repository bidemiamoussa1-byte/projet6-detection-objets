"""Choix et ouverture de la caméra : webcam du PC, téléphone en USB (Camo) ou téléphone en WiFi.

Ce fichier ne se lance pas seul : les autres scripts l'importent.

Téléphone en WiFi (recommandé) : application DroidCam sur le téléphone.
  - le PC et le téléphone doivent être sur le MÊME réseau WiFi
  - ouvrir DroidCam sur le téléphone : il affiche une adresse du type 192.168.1.23 et le port 4747
  - OpenCV lit directement le flux http://192.168.1.23:4747/video (aucun logiciel à installer sur le PC)
"""
import os, threading, time
import cv2

CAMERAS = {"0": "webcam du PC", "1": "téléphone USB (Camo)", "2": "téléphone WiFi (DroidCam)"}
FICHIER_ADRESSE = "camera_wifi.txt"     # on retient la dernière adresse tapée


class CameraWifi:
    """Lit le flux WiFi dans un thread séparé et garde seulement la DERNIÈRE image.

    Sans ça, les images s'accumulent dans un tampon quand le traitement (YOLO...)
    est plus lent que le téléphone : on verrait alors la scène avec plusieurs
    secondes de retard. Ici, on affiche toujours l'image la plus récente.
    """

    def __init__(self, adresse):
        self.cap = cv2.VideoCapture(adresse, cv2.CAP_FFMPEG)
        self.cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        self.image, self.ok, self.actif = None, False, True
        self.verrou = threading.Lock()
        threading.Thread(target=self._boucle, daemon=True).start()

        debut = time.time()                      # on attend la 1re image (5 s maximum)
        while self.image is None and time.time() - debut < 5:
            time.sleep(0.05)

    def _boucle(self):
        while self.actif:
            ok, image = self.cap.read()
            if not ok:
                time.sleep(0.01)
                continue
            with self.verrou:
                self.ok, self.image = True, image

    def isOpened(self):
        return self.image is not None

    def read(self):
        with self.verrou:
            if self.image is None:
                return False, None
            return True, self.image.copy()

    def release(self):
        self.actif = False
        self.cap.release()


def _adresse_wifi():
    """Demande l'adresse IP affichée par DroidCam (Entrée = la dernière utilisée)."""
    ancienne = open(FICHIER_ADRESSE).read().strip() if os.path.exists(FICHIER_ADRESSE) else ""
    texte = input(f"Adresse IP affichée sur le téléphone [{ancienne or 'ex : 192.168.1.23'}] : ").strip() or ancienne
    if not texte:
        raise SystemExit("Aucune adresse donnée")
    with open(FICHIER_ADRESSE, "w") as f:
        f.write(texte)
    if texte.startswith("http"):                 # adresse complète déjà donnée
        return texte
    if ":" not in texte:                         # seulement l'IP : on ajoute le port de DroidCam
        texte += ":4747"
    return f"http://{texte}/video"


def choisir_camera():
    """Demande dans le terminal quelle caméra utiliser, puis l'ouvre."""
    print("Quelle caméra ?")
    for numero, nom in CAMERAS.items():
        print(f"  {numero} = {nom}")
    choix = input("Ton choix : ").strip()
    if choix not in CAMERAS:
        raise SystemExit("Choix invalide : tape 0, 1 ou 2")

    if choix == "2":
        adresse = _adresse_wifi()
        print("Connexion à", adresse, "...")
        cap = CameraWifi(adresse)
        if not cap.isOpened():
            cap.release()
            raise SystemExit("Pas d'image reçue. Vérifie : même WiFi, DroidCam ouvert, "
                             "et que l'adresse s'ouvre dans le navigateur du PC.")
    else:
        # CAP_DSHOW = pilote vidéo de Windows (démarre plus vite)
        cap = cv2.VideoCapture(int(choix), cv2.CAP_DSHOW)
        if not cap.isOpened():
            raise SystemExit(f"Caméra introuvable : {CAMERAS[choix]} (Camo est-il lancé ?)")
    print("Caméra ouverte :", CAMERAS[choix])
    return cap
