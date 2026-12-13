@echo off
rem Default de doble click: motor_simple_v1 (ver la linea de ejecucion abajo).
rem Perfiles opt-in: --perfil c2 (acumulativo original) | --perfil h6_equilibrado_estatico_sentado_d005_agrupado_dedup (acumulativo agrupado) | resto de candidatas en scripts\motor_prueba.py.
rem Visor local de webcam con el motor de reglas seleccionado y GPU (CUDA) por defecto.
cd /d "%~dp0.."

call :elegir_python
if errorlevel 1 exit /b 2

rem Default de doble click: motor simple v1 @15 con filtro estatico anti-fantasmas (configs\motor_simple_v1_experimental.json; --perfil c2 o --perfil h6_equilibrado_estatico_sentado_d005_agrupado_dedup vuelven al acumulativo).
"%PY%" scripts\probar_camara.py ^
    --indice 0 ^
    --pesos models\best.pt ^
    --dispositivo cuda ^
    --perfil motor_simple_v1 ^
    --conf 0.10 ^
    --fps-objetivo 15 ^
    --imgsz 1280 ^
    --tolerar-huecos %*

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
