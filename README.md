# Projet 6 : détection et reconnaissance d'objets en temps réel

L'application reconnaît 6 objets sur une image ou devant une caméra : **casque, écouteurs, gourde, manette, souris, thermos**. On peut aussi lui apprendre un nouvel objet en quelques secondes.

![L'application](rapport/figures/application.png)

## Par où commencer

1. Lire **[GUIDE_DU_PROJET.docx](GUIDE_DU_PROJET.docx)** : il explique tout pas à pas, sans supposer que vous connaissez GitHub.

   Tout le monde peut consulter et télécharger ce projet. Seul le propriétaire de la page peut le modifier.
2. Pour comprendre comment tout a été fait et le refaire chez soi avec ses propres objets : **[TUTORIEL_REFAIRE_LE_PROJET.docx](TUTORIEL_REFAIRE_LE_PROJET.docx)**, écrit pour les débutants.
3. Lire **[le rapport en PDF](rapport/rapport_projet6.pdf)** ou [en Word](rapport/rapport_projet6.docx).
4. Essayer l'application (ci-dessous).

## Lancer l'application (Windows)

1. Installer [Python](https://www.python.org/downloads/) en cochant « Add python.exe to PATH ».
2. Télécharger le projet : bouton vert **Code**, puis **Download ZIP**. Extraire le ZIP.
3. Double-cliquer sur **`lancer_application.bat`**. La première fois, il installe les bibliothèques (Internet nécessaire).

Sur Mac ou Linux :

```
pip install -r requirements.txt
python application/app.py
```

## Où se trouve quoi

| Dossier ou fichier | Contenu |
|---|---|
| `GUIDE_DU_PROJET.docx` | Guide du groupe et liste des tâches |
| `TUTORIEL_REFAIRE_LE_PROJET.docx` | Refaire tout le projet, étape par étape |
| `rapport/` | Rapport (Word et PDF) et ses figures |
| `application/` | Application : `app.py` (fenêtre), `detecteur.py` (détection), `modeles/` (réseaux entraînés) |
| `base_images/` | 348 images : `brutes`, `fond_noir`, `masques`, et les cadres dans `annotations.csv` |
| `scripts/` | `choisir_images.py` (tri des images des vidéos), `preparer_base.py` (images et fond noir), `entrainer_yolo.py` (entraînement), `evaluer.py` (mesures) |
| `entrainement/` | Courbes, matrices de confusion, scores et modèle entraîné |

## Résultats sur les 42 images de test

| Images | Précision | Rappel | mAP50 | mAP50-95 |
|---|---|---|---|---|
| Brutes | 97,6 % | 99,6 % | 100 % | 89,4 % |
| Fond noir | 97,2 % | 98,4 % | 99,5 % | 99,2 % |

Vitesse sur un processeur i7-8850H, sans carte graphique : 24,5 images par seconde (15,5 avec un objet ajouté).

**À savoir :** les images de test viennent des mêmes vidéos que celles d'entraînement. Dans un autre lieu, les scores seront sans doute plus bas.

## Reste à faire

- [ ] Noter les résultats de la webcam dans le tableau du guide, puis essayer DroidCam
- [ ] La tester dans un autre lieu et avec plusieurs objets à la fois
- [ ] Remplir la page de garde du rapport et relire le rapport ensemble
- [ ] Préparer la présentation

Le détail de chaque tâche est dans le guide.

## Refaire l'entraînement (facultatif)

Le modèle est déjà entraîné. Pour recommencer (environ 2 h sans carte graphique) :

```
python scripts/entrainer_yolo.py
python scripts/evaluer.py
```

`entrainer_yolo.py` remplace les résultats du dossier `entrainement/`. `evaluer.py` installe ensuite le nouveau modèle dans l'application (`application/modeles/nos_objets.onnx`). Travaillez dans une copie du projet pour ne pas perdre le modèle actuel.

`preparer_base.py` a besoin des 7 vidéos d'origine. Elles ne sont pas dans le dépôt : il faut les demander au membre qui les a filmées.

## Premier prototype

Les fichiers Python placés à la racine sont la première version du projet, faite par REEVEHM. L'application actuelle en reprend l'idée : YOLO localise les objets et MobileNet compare les objets ajoutés.

| Fichier | Rôle |
|---|---|
| `prototype_final.py` | Prototype : YOLO + few-shot |
| `capture_dataset.py` | Prendre des photos : `python capture_dataset.py tasse` |
| `importer_photos.py` | Importer des photos du téléphone |
| `extraire_images_video.py` | Extraire des photos d'une vidéo |
| `augmentation.py` | Créer des variantes des photos |
| `fewshot_test.py`, `fewshot_live.py` | Essais du few-shot seul |
| `detection_yolo_cameras.py` | Essai de YOLO seul |
| `outils_cameras.py` | Choix de la caméra |

Le sujet complet est dans `IMG_2179.jpeg`.

## Outils et sources

Ultralytics YOLOv8, PyTorch, ONNX Runtime, OpenCV, rembg (IS-Net), MobileNetV3. Claude (assistant IA) a aidé à l'écriture du code, aux mesures et à la rédaction. La bibliographie complète est dans le rapport.
