@echo off
rem Visor web con webcam local (auto): sondea que indice de OpenCV entrega
rem frames en ESTE pc y abre el mismo visor que probar_web_camara_local.bat
rem con ese indice. Es la opcion para un pc donde no se sabe si la webcam
rem es el indice 0; el bat clasico queda intacto para el pc ya verificado.
rem El script de sondeo imprime solo el indice por stdout (los avisos van
rem a stderr y se ven en esta consola).
cd /d "%~dp0.."

call :elegir_python
if errorlevel 1 exit /b 2

for /f "delims=" %%i in ('"%PY%" scripts\sondear_camara.py') do set "INDICE=%%i"
if not defined INDICE (
    echo error: el sondeo no encontro ninguna webcam que entregue frames.
    echo Revisa los permisos de Windows para la camara, que ninguna otra
    echo aplicacion la este usando y que la camara este conectada.
    pause
    exit /b 2
)

echo Camara usable en el indice %INDICE%.
echo Se abrira en http://127.0.0.1:8090/

"%PY%" scripts\probar_web.py ^
    --pesos models\best.pt ^
    --dispositivo cuda ^
    --perfil motor_simple_v1 ^
    --conf 0.10 ^
    --fps-objetivo 15 ^
    --imgsz 1280 ^
    --camara-indice %INDICE% ^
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
