@echo off
rem Visor web con webcam local: la MISMA pagina que probar_web_camara.bat
rem (oscura, con tarjetas y banner), pero con la camara del PC por indice
rem en vez del movil por IP Webcam. Para que la UI no duela a la vista.
rem Mismos umbrales que el resto de lanzadores: la decision es la misma;
rem solo cambia la fuente (indice local) y la presentacion (web).
cd /d "%~dp0.."

call :elegir_python
if errorlevel 1 exit /b 2

echo Visor web con webcam local (indice 0).
echo Se abrira en http://127.0.0.1:8090/

"%PY%" scripts\probar_web.py ^
    --pesos models\best.pt ^
    --dispositivo cuda ^
    --perfil motor_simple_v1 ^
    --conf 0.10 ^
    --fps-objetivo 15 ^
    --imgsz 1280 ^
    --camara-indice 0 ^
    --tolerar-huecos ^
    --abrir ^
    --puerto 8090 ^
    --log-metricas logs\camara-web.jsonl %*

if errorlevel 1 pause
exit /b 0

:elegir_python
set "PY="
for %%C in (
    "%PYTHON%"
    "%~dp0..\.venv\Scripts\python.exe"
    "C:\Users\mikel\anaconda3\envs\pia-gpu\python.exe"
    "python"
) do (
    if not defined PY call :probar_candidato %%C
)
if not defined PY (
    echo error: no encuentro un interprete con OpenCV y ultralytics instalados.
    pause
    exit /b 2
)
echo Interprete: %PY%
exit /b 0

:probar_candidato
set "CANDIDATO=%~1"
if /i "%CANDIDATO%"=="python" goto :probar_del_path
if not exist "%CANDIDATO%" exit /b 0
"%CANDIDATO%" -c "import cv2, ultralytics" >nul 2>&1
if not errorlevel 1 set "PY=%CANDIDATO%"
exit /b 0

:probar_del_path
python -c "import cv2, ultralytics" >nul 2>&1
if not errorlevel 1 set "PY=python"
exit /b 0
