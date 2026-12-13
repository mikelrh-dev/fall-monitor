@echo off
rem Perfiles H6 @15 FPS (opt-in): --perfil h6_equilibrado | h6_conservador | h6_sensible | h6_equilibrado_estatico | h6_equilibrado_estatico_sentado | h6_equilibrado_estatico_sentado_d005 --conf 0.10
rem C2 sigue siendo el default; candidatas experimentales sin promover.
rem Visor web con la camara del movil (app IP Webcam) y la pose dibujada.
rem Vive en lanzadores\, junto a config_camara.txt.
rem Lee de ahi la IP del movil y los puertos; no hay que escribir nada mas.
rem Se situa en la raiz del paquete para que las rutas relativas funcionen.
cd /d "%~dp0.."

set "CONFIG=%~dp0config_camara.txt"
if not exist "%CONFIG%" (
    echo error: no existe %CONFIG%
    pause
    exit /b 2
)

set "MOVIL="
set "PUERTO_MOVIL="
set "PUERTO_VISOR="
for /f "usebackq eol=# tokens=1,* delims==" %%A in ("%CONFIG%") do (
    if /i "%%A"=="MOVIL" set "MOVIL=%%B"
    if /i "%%A"=="PUERTO_MOVIL" set "PUERTO_MOVIL=%%B"
    if /i "%%A"=="PUERTO_VISOR" set "PUERTO_VISOR=%%B"
)

if not defined PUERTO_MOVIL set "PUERTO_MOVIL=8080"
if not defined PUERTO_VISOR set "PUERTO_VISOR=8090"

if not defined MOVIL (
    echo.
    echo Falta MOVIL en lanzadores\config_camara.txt.
    echo Abre IP Webcam en el movil y mira "IPv4 address" en la parte de abajo.
    set /p MOVIL=IP del movil:
)
if not defined MOVIL (
    echo error: sin IP del movil no hay camara que abrir.
    pause
    exit /b 2
)

call :elegir_python
if errorlevel 1 exit /b 2

echo Camara del movil: http://%MOVIL%:%PUERTO_MOVIL%/video
echo Visor: se abrira en la IP de este equipo (puerto %PUERTO_VISOR%).
echo.
echo Avisos:
echo  - El movil y este equipo deben estar en la misma red wifi.
echo  - IP Webcam tiene que estar "Start server" (pantalla encendida).
echo  - Windows puede pedir permiso de firewall: acepta la red privada.
echo.
echo El visor usa GPU (CUDA) por defecto con models\best.pt.
echo.

rem Los argumentos de la linea de comandos se aplican despues y mandan.
rem
rem Mismos umbrales que el lanzador de videos (--tolerar-huecos y los valores
rem por defecto del visor): la decision tiene que ser la misma en los dos. La
rem camara solo aporta otro reloj y otra escena, no otras reglas.
rem Default de doble click: motor simple v1 con filtro estatico anti-fantasmas (configs\motor_simple_v1_experimental.json; --perfil c2 o --perfil h6_equilibrado_estatico_sentado_d005_agrupado_dedup vuelven al acumulativo).
"%PY%" scripts\probar_web.py ^
    --pesos models\best.pt ^
    --dispositivo cuda ^
    --perfil motor_simple_v1 ^
    --conf 0.10 ^
    --fps-objetivo 15 ^
    --imgsz 1280 ^
    --camara "http://%MOVIL%:%PUERTO_MOVIL%/video" ^
    --tolerar-huecos ^
    --host 0.0.0.0 ^
    --puerto %PUERTO_VISOR% ^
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
