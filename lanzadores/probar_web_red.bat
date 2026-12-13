@echo off
rem Perfiles H6 @15 FPS (opt-in): --perfil h6_equilibrado | h6_conservador | h6_sensible | h6_equilibrado_estatico | h6_equilibrado_estatico_sentado | h6_equilibrado_estatico_sentado_d005 --conf 0.10
rem C2 sigue siendo el default; candidatas experimentales sin promover.
rem Lanzador del visor web para la red local. Vive en lanzadores\.
rem El puerto se lee de config_red.txt (misma carpeta que este .bat).
rem La IP no se configura: el visor detecta la de este equipo al arrancar.
rem Se situa en la raiz del paquete para que las rutas relativas funcionen.
cd /d "%~dp0.."

set "CONFIG=%~dp0config_red.txt"
if not exist "%CONFIG%" (
    echo error: no existe %CONFIG%
    pause
    exit /b 2
)

set "PUERTO="
for /f "usebackq eol=# tokens=1,* delims==" %%A in ("%CONFIG%") do (
    if /i "%%A"=="PUERTO" set "PUERTO=%%B"
)
if not defined PUERTO set "PUERTO=8080"

call :elegir_python
if errorlevel 1 exit /b 2

echo Puerto: %PUERTO%
echo La IP de este equipo se detecta sola al arrancar el visor.
echo.
echo Windows puede pedir permiso de firewall la primera vez: acepta la red privada.
echo.

rem GPU (CUDA) por defecto con el peso especializado models\best.pt.
rem Los argumentos de la linea de comandos se aplican despues y mandan.
rem Default de doble click: motor_simple_v1 (unificado con camara/video; --perfil c2 o --perfil h6_equilibrado_estatico_sentado_d005_agrupado_dedup vuelven al acumulativo como referencia historica).
"%PY%" scripts\probar_web.py ^
    --pesos models\best.pt ^
    --dispositivo cuda ^
    --perfil motor_simple_v1 ^
    --conf 0.10 ^
    --fps-objetivo 15 ^
    --imgsz 1280 ^
    --tolerar-huecos ^
    --host 0.0.0.0 ^
    --puerto %PUERTO% ^
    --abrir ^
    --abrir-en-red %*

if errorlevel 1 pause
exit /b 0


:elegir_python
rem Prueba candidatos en orden y se queda con el primero que pueda importar
rem ultralytics: %PYTHON%, entorno pia-gpu, .venv del paquete y PATH.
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
    echo error: no encuentro un interprete con ultralytics instalado.
    echo Define la variable PYTHON o instala requirements.txt en .venv.
    pause
    exit /b 2
)
echo Interprete: %PY%
exit /b 0


:probar_candidato
rem %1 es una ruta entre comillas o la palabra python del PATH.
set "CANDIDATO=%~1"
if /i "%CANDIDATO%"=="python" goto :probar_del_path
if not exist "%CANDIDATO%" exit /b 0
"%CANDIDATO%" -c "import ultralytics" >nul 2>&1
if not errorlevel 1 set "PY=%CANDIDATO%"
exit /b 0

:probar_del_path
python -c "import ultralytics" >nul 2>&1
if not errorlevel 1 set "PY=python"
exit /b 0
