"""Détection d'objets en temps réel avec YOLOv8n.

Utilisation :
    python detection_yolo_cameras.py      (le programme demande quelle caméra)
ECHAP = quitter
"""
import os, time
import cv2
from ultralytics import YOLO
from outils_cameras import choisir_camera

TAILLE = 320   # YOLO réduit chaque image à 320 px : 4x moins de calcul qu'en 640

# YOLOv8n ("n" = nano, le plus petit). On l'utilise au format ONNX,
# plus rapide sur processeur que le format PyTorch (.pt).
if not os.path.exists("yolov8n.onnx"):
    YOLO("yolov8n.pt").export(format="onnx", imgsz=TAILLE)   # conversion, une seule fois
modele = YOLO("yolov8n.onnx", task="detect")
cap = choisir_camera()

fps, t_prec = 0.0, time.time()
while True:
    ok, image = cap.read()
    if not ok:
        break

    resultat = modele(image, imgsz=TAILLE, verbose=False)[0]   # détection
    vue = resultat.plot()                                       # dessine cadres + noms + scores

    # FPS de la boucle complète (lecture + détection + affichage).
    # Moyenne glissante : 90 % ancienne valeur + 10 % nouvelle -> chiffre stable.
    maintenant = time.time()
    fps = 0.9 * fps + 0.1 * (1 / (maintenant - t_prec))
    t_prec = maintenant

    cv2.putText(vue, f"FPS : {fps:.1f}", (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
    cv2.imshow("Detection YOLO", vue)
    if cv2.waitKey(1) == 27:
        break

cap.release()
cv2.destroyAllWindows()
