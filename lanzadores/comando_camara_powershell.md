# Webcam por PowerShell (DirectShow por entorno)

Ejecutar desde la raíz del repositorio, en PowerShell y con el `.venv` creado:

```powershell
$env:OPENCV_VIDEOIO_PRIORITY_DSHOW = "9999"
& .\.venv\Scripts\python.exe scripts\probar_web.py --pesos models\best.pt --dispositivo cuda --perfil motor_simple_v1 --conf 0.10 --fps-objetivo 15 --imgsz 1280 --camara-indice 0 --tolerar-huecos --abrir --puerto 8090
```

La variable solo vive en esa sesión de PowerShell y hace que OpenCV pruebe primero DirectShow al abrir la webcam, sin modificar código. Es la vía para PCs donde el backend por defecto abre la cámara pero no entrega frames.

El índice `0` es el del equipo donde se verificó; cámbialo si en el tuyo la webcam enumera en otro índice. Cierra antes cualquier otra aplicación que esté usando la cámara y, si el puerto 8090 está ocupado, cambia `--puerto` por otro libre.
