@echo off
rem Perfiles H6 @15 FPS (opt-in): --perfil h6_equilibrado | h6_conservador | h6_sensible | h6_equilibrado_estatico | h6_equilibrado_estatico_sentado | h6_equilibrado_estatico_sentado_d005 --conf 0.10
rem Ojo: el cacheado usa la cache 8 FPS; los numeros @15 son de la cache derivada H6 (replay).
rem Reproductor web de diagn?stico con predicciones cacheadas train (sin YOLO).
cd /d "%~dp0.."

call :elegir_python
if errorlevel 1 exit /b 2

"%PY%" scripts\probar_web.py ^
    --modo cacheado ^
    --perfil motor_simple_v1 ^
    --dispositivo cpu ^
    --tolerar-huecos ^
    --puerto 8765 ^
    --abrir %*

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
    echo error: no encuentro un interprete con OpenCV instalado.
    pause
    exit /b 2
)
echo Interprete: %PY%
exit /b 0

:probar_candidato
set "CANDIDATO=%~1"
if /i "%CANDIDATO%"=="python" goto :probar_del_path
if not exist "%CANDIDATO%" exit /b 0
"%CANDIDATO%" -c "import cv2" >nul 2>&1
if not errorlevel 1 set "PY=%CANDIDATO%"
exit /b 0

:probar_del_path
python -c "import cv2" >nul 2>&1
if not errorlevel 1 set "PY=python"
exit /b 0
