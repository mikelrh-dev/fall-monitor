@echo off
rem Demo guiada (docs\demo.md): misma pagina que el visor de video, pero la
rem lista viene de data\manifests\demo_seleccion.csv, en orden de presentacion:
rem exitos primero y los fallos conocidos (un FN y un FP medidos) al final.
rem No es una evaluacion: el diagnostico honesto sigue en el manifiesto por defecto.
cd /d "%~dp0.."

call :elegir_python
if errorlevel 1 exit /b 2

"%PY%" scripts\probar_web.py ^
    --manifiesto data\manifests\demo_seleccion.csv ^
    --pesos models\best.pt ^
    --dispositivo cuda ^
    --perfil motor_simple_v1 ^
    --conf 0.10 ^
    --imgsz 1280 ^
    --fps-objetivo 15 ^
    --tolerar-huecos ^
    --puerto 8765 ^
    --abrir %*

if errorlevel 1 pause
exit /b 0


:elegir_python
rem Prueba candidatos en orden y se queda con el primero que pueda importar
rem ultralytics: %PYTHON%, .venv del paquete y PATH.
set "PY="
for %%C in (
    "%PYTHON%"
    "%~dp0..\.venv\Scripts\python.exe"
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
