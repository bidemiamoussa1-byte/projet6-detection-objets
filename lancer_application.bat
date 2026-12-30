@echo off
cd /d "%~dp0"
title Projet 6 - Detection d'objets
python --version >nul 2>&1
if errorlevel 1 (
  echo Python n'est pas installe. Installez-le depuis https://www.python.org/downloads/
  echo et cochez la case "Add python.exe to PATH" pendant l'installation.
  pause
  exit /b 1
)
if not exist ".venv\pret.txt" (
  echo Premiere utilisation : installation des bibliotheques.
  echo Il faut Internet. Cela peut prendre plusieurs minutes, ne fermez pas cette fenetre.
  python -m venv .venv
  ".venv\Scripts\python.exe" -m pip install -r requirements.txt
  if errorlevel 1 (
    echo.
    echo L'installation a echoue. Verifiez Internet, puis relancez ce fichier.
    pause
    exit /b 1
  )
  echo ok> ".venv\pret.txt"
)
echo Ouverture de l'application. Gardez cette fenetre ouverte...
".venv\Scripts\python.exe" application\app.py
if errorlevel 1 pause
