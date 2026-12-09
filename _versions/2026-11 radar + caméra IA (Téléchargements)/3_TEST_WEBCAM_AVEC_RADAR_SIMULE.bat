@echo off
REM ============================================================
REM  Skyloc - webcam + FAUX radar qui signale une cible au CENTRE de l'image
REM  Montrez une photo de drone au centre de la webcam (dans le cercle "R#1")
REM  -> au bout de ~1 s : "ALERTE DRONE CONFIRME (radar + IA)" + bip
REM  Montrez une photo d'oiseau -> "PAS UN DRONE (oiseau)"
REM ============================================================
cd /d "%~dp0"
set DEVICE=0
.venv\Scripts\python -c "import torch,sys; sys.exit(0 if torch.cuda.is_available() else 1)" || set DEVICE=cpu
start "Faux radar (fermer pour arreter)" .venv\Scripts\python tools\radar_simulator.py --fixed 0 10 --range 250
.venv\Scripts\python run_live.py --source 0 --device %DEVICE%
taskkill /FI "WINDOWTITLE eq Faux radar*" /F >nul 2>&1
pause
