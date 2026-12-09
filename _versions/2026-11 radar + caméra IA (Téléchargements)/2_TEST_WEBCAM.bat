@echo off
REM ============================================================
REM  Skyloc - test rapide avec la webcam du PC (camera seule, sans radar)
REM  Montrez a la webcam une photo/video de drone (sur votre telephone par ex.)
REM  -> boite rouge "drone" + bandeau orange "Drone vu par la camera"
REM  Touches : q = quitter, f = plein ecran, s = capture
REM ============================================================
cd /d "%~dp0"
set DEVICE=0
.venv\Scripts\python -c "import torch,sys; sys.exit(0 if torch.cuda.is_available() else 1)" || set DEVICE=cpu
.venv\Scripts\python run_live.py --source 0 --no-radar --device %DEVICE%
pause
