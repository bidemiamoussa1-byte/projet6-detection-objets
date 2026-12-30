"""Application de détection d'objets en temps réel.

Lancer :  python application/app.py
"""
import os, queue, random, threading, time
import tkinter as tk
from tkinter import filedialog, messagebox, simpledialog, ttk
import cv2
from PIL import Image, ImageDraw, ImageFont, ImageTk
from detecteur import RACINE, Detecteur, lire_image

TESTS = os.path.join(RACINE, "base_images", "brutes", "test")
TYPES = [("Images", "*.jpg *.jpeg *.png *.bmp *.webp")]
COULEURS = {"casque": "#e6550d", "ecouteurs": "#3182bd", "gourde": "#31a354",
            "manette": "#8856a7", "souris": "#d6278a", "thermos": "#008c95"}
AJOUT = "#c79100"
NB_VUES = 15                 # images prises pour enregistrer un objet à la caméra


def dessiner(image, trouves):
    """Dessine les cadres avec PIL (OpenCV n'écrit pas les accents)."""
    vue = Image.fromarray(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
    d, u = ImageDraw.Draw(vue), max(vue.size) / 640
    try:
        police = ImageFont.truetype("arial.ttf", int(18 * u))
    except OSError:
        police = ImageFont.load_default()
    for t in trouves:
        x1, y1, x2, y2 = t["cadre"]
        c = AJOUT if t["ajoute"] else COULEURS.get(t["nom"], "#444444")
        texte = f" {t['nom']} {t['score']:.0%} "
        d.rectangle((x1, y1, x2, y2), outline=c, width=max(2, int(3 * u)))
        larg = d.textlength(texte, font=police)
        x, y = max(0, min(x1, vue.width - larg)), max(0, y1 - int(23 * u))
        d.rectangle((x, y, x + larg, y + int(23 * u)), fill=c)
        d.text((x, y), texte, fill="white", font=police)
    return vue


class Camera(threading.Thread):
    """Lit la caméra et détecte dans un fil séparé, pour ne pas bloquer la fenêtre."""

    def __init__(self, source, detecteur, sortie):
        super().__init__(daemon=True)
        self.source, self.detecteur, self.sortie = source, detecteur, sortie
        self.actif, self.demande = True, None

    def publier(self, *message):
        if self.sortie.full():                  # la fenêtre est en retard : on saute l'ancienne image
            try:
                self.sortie.get_nowait()
            except queue.Empty:
                pass
        self.sortie.put((self, *message))

    def ouvrir(self):
        if self.source.isdigit():
            return cv2.VideoCapture(int(self.source), cv2.CAP_DSHOW if os.name == "nt" else cv2.CAP_ANY)
        s = self.source                         # téléphone : adresse affichée par DroidCam
        if not s.startswith("http"):
            s = f"http://{s if ':' in s else s + ':4747'}/video"
        return cv2.VideoCapture(s)

    def run(self):
        cap = None
        try:
            cap = self.ouvrir()
            cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
            fps, avant, vecteurs = 0.0, time.time(), []
            while self.actif:
                ok, image = cap.read()
                if not ok:
                    self.publier("erreur", "Aucune image reçue de la caméra.")
                    return
                if self.demande:
                    cadre = self.detecteur.cadre_presente(image)
                    vecteurs.append(self.detecteur.vecteurs(image, [cadre])[0])
                    trouves = [dict(nom=f"{self.demande} {len(vecteurs)}/{NB_VUES}", score=1, cadre=cadre, ajoute=True)]
                    if len(vecteurs) == NB_VUES:
                        self.detecteur.ajouter(self.demande, vecteurs)
                        self.demande, vecteurs = None, []
                    time.sleep(0.15)            # laisse le temps de tourner l'objet
                else:
                    trouves = self.detecteur.detecter(image)
                t = time.time()
                instant = 1 / max(t - avant, 1e-6)
                fps, avant = (0.9 * fps + 0.1 * instant if fps else instant), t
                self.publier("image", image, trouves, fps)
        except Exception as e:
            self.publier("erreur", str(e))
        finally:
            if cap is not None:
                cap.release()


class Application(tk.Tk):
    def __init__(self):
        super().__init__()
        self.title("Projet 6 - Détection et reconnaissance d'objets")
        self.geometry("1080x700")
        self.minsize(860, 560)
        self.detecteur = Detecteur()
        self.camera, self.file, self.vue = None, queue.Queue(maxsize=1), None

        gauche = ttk.Frame(self, padding=14)
        gauche.pack(side="left", fill="y")
        self.zone = tk.Label(self, bg="#1c1f24", fg="#c8ccd2", font=("Segoe UI", 13),
                             text="Choisis une image ou démarre la caméra")
        self.zone.pack(side="right", fill="both", expand=True)
        self.zone.bind("<Configure>", lambda e: self.afficher())

        def titre(texte):
            ttk.Label(gauche, text=texte, font=("Segoe UI", 11, "bold")).pack(anchor="w", pady=(12, 4))

        def bouton(texte, action):
            b = ttk.Button(gauche, text=texte, command=action, width=32)
            b.pack(fill="x", pady=2)
            return b

        titre("Image")
        bouton("Choisir une image de test", self.choisir_test)
        bouton("Image de test au hasard", self.test_hasard)
        bouton("Choisir dans la galerie", self.choisir_galerie)
        titre("Caméra")
        ligne = ttk.Frame(gauche)
        ligne.pack(fill="x", pady=2)
        ttk.Label(ligne, text="Source :").pack(side="left")
        self.source = ttk.Entry(ligne)
        self.source.insert(0, "0")
        self.source.pack(side="left", fill="x", expand=True, padx=(6, 0))
        ttk.Label(gauche, text="0 = webcam, ou adresse IP de DroidCam", foreground="#666").pack(anchor="w")
        self.bouton_camera = bouton("Démarrer la caméra", self.basculer_camera)
        titre("Nouvel objet")
        bouton("Ajouter un objet", self.ajouter_objet)
        bouton("Oublier un objet ajouté", self.oublier_objet)
        titre("Résultat")
        self.resultat = tk.Text(gauche, width=36, height=11, font=("Segoe UI", 10), relief="flat",
                                bg="#f4f5f7", padx=8, pady=8, wrap="word", state="disabled")
        self.resultat.pack(fill="both", expand=True)
        self.protocol("WM_DELETE_WINDOW", self.quitter)
        self.after(15, self.relever)

    # ---------- affichage ----------
    def ecrire(self, texte):
        self.resultat.config(state="normal")
        self.resultat.delete("1.0", "end")
        self.resultat.insert("1.0", texte)
        self.resultat.config(state="disabled")

    def afficher(self):
        if self.vue is None:
            return
        w, h = self.zone.winfo_width(), self.zone.winfo_height()
        r = min(w / self.vue.width, h / self.vue.height)
        petite = self.vue.resize((max(1, int(self.vue.width * r)), max(1, int(self.vue.height * r))))
        self.photo = ImageTk.PhotoImage(petite)       # garder une référence, sinon l'image disparaît
        self.zone.config(image=self.photo, text="")

    def resumer(self, trouves):
        if not trouves:
            return "Aucun objet reconnu."
        return "\n".join(f"• {t['nom']} : {t['score']:.0%}" + (" (objet ajouté)" if t["ajoute"] else "")
                         for t in sorted(trouves, key=lambda t: -t["score"]))

    # ---------- images ----------
    def analyser(self, chemin, attendu=None):
        self.arreter_camera()
        image = lire_image(chemin)
        if image is None:
            messagebox.showerror("Image", "Cette image ne peut pas être lue (utilise JPG ou PNG).")
            return
        debut = time.time()
        trouves = self.detecteur.detecter(image)
        duree = (time.time() - debut) * 1000
        self.vue = dessiner(image, trouves)
        self.afficher()
        texte = f"{os.path.basename(chemin)}\n\n{self.resumer(trouves)}\n\nTemps : {duree:.0f} ms"
        if attendu:
            juste = any(t["nom"] == attendu for t in trouves)
            texte += f"\nRéponse attendue : {attendu}\n" + ("→ Correct" if juste else "→ Raté")
        self.ecrire(texte)

    def analyser_test(self, chemin):
        """Pour une image de test, la bonne réponse est le nom de son dossier."""
        dossier = os.path.dirname(os.path.abspath(chemin))
        dans_test = os.path.normcase(os.path.dirname(dossier)) == os.path.normcase(os.path.abspath(TESTS))
        self.analyser(chemin, os.path.basename(dossier) if dans_test else None)

    def choisir_test(self):
        chemin = filedialog.askopenfilename(title="Images de test", initialdir=TESTS, filetypes=TYPES)
        if chemin:
            self.analyser_test(chemin)

    def test_hasard(self):
        images = [os.path.join(d, f) for d, _, fs in os.walk(TESTS) for f in fs]
        if not images:
            messagebox.showerror("Test", f"Aucune image dans {TESTS}")
            return
        self.analyser_test(random.choice(images))

    def choisir_galerie(self):
        chemin = filedialog.askopenfilename(title="Choisir une image", filetypes=TYPES)
        if chemin:
            self.analyser(chemin)

    # ---------- caméra ----------
    def basculer_camera(self):
        if self.camera:
            self.arreter_camera()
            return
        self.camera = Camera(self.source.get().strip() or "0", self.detecteur, self.file)
        self.camera.start()
        self.bouton_camera.config(text="Arrêter la caméra")
        self.ecrire("Ouverture de la caméra...")

    def arreter_camera(self):
        if self.camera:
            self.camera.actif = False
            self.camera.join(timeout=3)
            self.camera = None
            self.bouton_camera.config(text="Démarrer la caméra")

    def relever(self):
        """Récupère la dernière image traitée par le fil de la caméra."""
        try:
            origine, genre, *reste = self.file.get_nowait()
            if origine is self.camera:              # ignore les restes d'une caméra arrêtée
                if genre == "erreur":
                    self.arreter_camera()
                    self.ecrire("Caméra arrêtée.")
                    messagebox.showerror("Caméra", reste[0])
                else:
                    image, trouves, fps = reste
                    self.vue = dessiner(image, trouves)
                    self.afficher()
                    self.ecrire(f"{fps:.1f} images par seconde\n\n{self.resumer(trouves)}")
        except queue.Empty:
            pass
        self.after(15, self.relever)

    # ---------- few-shot ----------
    def ajouter_objet(self):
        nom = simpledialog.askstring("Nouvel objet", "Nom de l'objet :", parent=self)
        nom = (nom or "").strip()
        if not nom:
            return
        if nom.lower() in COULEURS:
            messagebox.showinfo("Nouvel objet", f"« {nom} » fait déjà partie des objets connus.")
            return
        if self.camera:
            messagebox.showinfo("Nouvel objet", "Place l'objet au centre, clique sur OK, puis tourne-le lentement.")
            if self.camera:
                self.camera.demande = nom
            return
        chemins = filedialog.askopenfilenames(title=f"Photos de « {nom} » (5 ou plus, objet au centre)", filetypes=TYPES)
        images = [i for i in map(lire_image, chemins) if i is not None]
        if not images:
            return
        self.detecteur.ajouter(nom, [self.detecteur.vecteurs(i, [self.detecteur.cadre_presente(i)])[0] for i in images])
        self.ecrire(f"« {nom} » ajouté avec {len(images)} photo(s).")

    def oublier_objet(self):
        noms = list(self.detecteur.ajoutes)
        if not noms:
            messagebox.showinfo("Objets ajoutés", "Aucun objet ajouté pour l'instant.")
            return
        nom = simpledialog.askstring("Oublier un objet", "Objets ajoutés : " + ", ".join(noms) + "\n\nNom à oublier :", parent=self)
        if nom in noms:
            self.detecteur.oublier(nom)
            self.ecrire(f"« {nom} » oublié.")

    def quitter(self):
        self.arreter_camera()
        self.destroy()


if __name__ == "__main__":
    Application().mainloop()
