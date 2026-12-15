# Si el lanzamiento de la webcam falla

Comandos para ejecutar el visor con webcam forzando DirectShow por entorno, sin modificar código. Ejecutarlos desde la raíz del repositorio, con el `.venv` creado. La variable solo vive en esa sesión de terminal.

El índice `0` es el del equipo donde se verificó; cámbialo si en el tuyo la webcam enumera en otro índice. Cierra antes cualquier otra aplicación que esté usando la cámara.

## Comando normal

En CMD:

```bat
set OPENCV_VIDEOIO_PRIORITY_DSHOW=9999
.venv\Scripts\python.exe scripts\probar_web.py --pesos models\best.pt --dispositivo cuda --perfil motor_simple_v1 --conf 0.10 --fps-objetivo 15 --imgsz 1280 --camara-indice 0 --tolerar-huecos --abrir --puerto 8090
```

En PowerShell:

```powershell
$env:OPENCV_VIDEOIO_PRIORITY_DSHOW = "9999"
& .\.venv\Scripts\python.exe scripts\probar_web.py --pesos models\best.pt --dispositivo cuda --perfil motor_simple_v1 --conf 0.10 --fps-objetivo 15 --imgsz 1280 --camara-indice 0 --tolerar-huecos --abrir --puerto 8090
```

## Si la web no carga

Lanza el visor sin abrir el navegador automáticamente y en otro puerto (8091, por si el 8090 está ocupado). Deja la consola abierta y abre a mano <http://127.0.0.1:8091/> en el navegador. Para parar el visor, vuelve a la consola y pulsa `Ctrl+C`.

En CMD:

```bat
set OPENCV_VIDEOIO_PRIORITY_DSHOW=9999
.venv\Scripts\python.exe scripts\probar_web.py --pesos models\best.pt --dispositivo cuda --perfil motor_simple_v1 --conf 0.10 --fps-objetivo 15 --imgsz 1280 --camara-indice 0 --tolerar-huecos --puerto 8091
```

En PowerShell:

```powershell
$env:OPENCV_VIDEOIO_PRIORITY_DSHOW = "9999"
& .\.venv\Scripts\python.exe scripts\probar_web.py --pesos models\best.pt --dispositivo cuda --perfil motor_simple_v1 --conf 0.10 --fps-objetivo 15 --imgsz 1280 --camara-indice 0 --tolerar-huecos --puerto 8091
```

Si ni así carga, copia el error exacto que salga en la consola: suele decir si es el intérprete, el puerto o la cámara.
