@echo off
REM ============================================================
REM  Skyloc - installation (a faire UNE seule fois, ~5-10 min)
REM  Prerequis : Python 3.10 a 3.12 installe (python.org, cocher "Add to PATH")
REM ============================================================
cd /d "%~dp0"
if exist .venv\Scripts\python.exe goto deps
echo Creation de l'environnement Python...
python -m venv .venv
if errorlevel 1 (
  echo.
  echo [ERREUR] Python introuvable. Installez Python 3.12 depuis https://www.python.org/downloads/
  echo          en cochant "Add python.exe to PATH", puis relancez ce fichier.
  pause & exit /b 1
)
:deps
echo Installation de PyTorch (GPU NVIDIA si present)...
.venv\Scripts\python -m pip install --upgrade pip
.venv\Scripts\python -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128
echo Installation des autres dependances...
.venv\Scripts\python -m pip install -r requirements.txt
echo.
.venv\Scripts\python -c "import torch; print('GPU detecte :', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'aucun (mode CPU, plus lent mais ca marche)')"
echo.
echo Installation terminee. Lancez 2_TEST_WEBCAM.bat
pause
