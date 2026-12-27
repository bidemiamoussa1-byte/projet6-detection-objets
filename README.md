# Projet 6 : détection et reconnaissance d'objets en temps réel

YOLO localise les objets, puis un réseau MobileNet (few-shot learning) leur donne un nom.
On peut ajouter un nouvel objet en direct, avec quelques images seulement.
Le sujet complet est dans `IMG_2179.jpeg`.

## Installation

Python 3.12 est la version utilisée.

```
pip install -r requirements.txt
```

## Lancer le prototype

```
python prototype_final.py
```

- **N** : enregistrer un nouvel objet, placé au centre (son nom se tape dans le terminal)
- **ECHAP** : quitter

Le programme demande quelle caméra utiliser. Pour un téléphone en WiFi : installer
l'application DroidCam, se mettre sur le même réseau WiFi que le PC, puis taper
l'adresse IP affichée sur le téléphone.

## Les photos

Les photos ne sont pas dans ce dépôt. Le prototype démarre sans elles, mais ne connaît
alors aucun objet : en ajouter avec **N**, ou prendre des photos avec `capture_dataset.py`.
`augmentation.py`, `fewshot_test.py` et `fewshot_live.py` ont besoin du dossier `dataset/`.

## Les fichiers

| Fichier | Rôle |
|---|---|
| `prototype_final.py` | Prototype : YOLO + few-shot |
| `capture_dataset.py` | Prendre des photos : `python capture_dataset.py tasse` (ajouter `test` pour la série de test) |
| `importer_photos.py` | Importer des photos du téléphone |
| `extraire_images_video.py` | Extraire des photos d'une vidéo |
| `augmentation.py` | Créer des variantes des photos dans `dataset_aug/` |
| `fewshot_test.py` | Mesurer la précision du few-shot (il faut au moins 2 objets) |
| `fewshot_live.py` | Première version : few-shot seul |
| `detection_yolo_cameras.py` | Première version : YOLO seul |
| `outils_cameras.py` | Choix de la caméra, utilisé par les autres scripts |

## Reste à faire

- [ ] Refaire les photos de la bouteille et ajouter 3 ou 4 objets (30 à 40 photos variées chacun)
- [ ] Faire une série de photos séparée dans `test/`
- [ ] Comparer les résultats avec et sans augmentation
- [ ] Évaluer la précision, les FPS et la robustesse
