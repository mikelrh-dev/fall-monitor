@echo off
rem Reproductor web cacheado a <=30 FPS (cache derivada H6 f2d423dc, sin YOLO).
rem Perfiles: --perfil motor_simple_v1 (default) | c2 | h6_equilibrado | h6_conservador | h6_sensible | h6_equilibrado_estatico | h6_equilibrado_estatico_sentado | h6_equilibrado_estatico_sentado_d005
rem Ejemplo: probar_web_cacheado15.bat --perfil h6_equilibrado
rem El modo cacheado clasico (8 FPS, cache b2c1b714) sigue en probar_web_cacheado.bat.
cd /d "%~dp0.."

call :elegir_python
if errorlevel 1 exit /b 2

rem Default de doble click: motor_simple_v1; --perfil c2 vuelve al acumulativo original.
"%PY%" scripts\probar_web.py ^
    --modo cacheado15 ^
    --dispositivo cpu ^
    --perfil motor_simple_v1 ^
    --fps-objetivo 15 ^
    --conf 0.10 ^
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
