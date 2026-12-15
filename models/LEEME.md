# Pesos

El runtime usa un único peso: `models/best.pt` (7.922.734 bytes). Es el checkpoint definitivo de la corrida `n1280_split_v4_lr001_final` de YOLO26n-pose a 1280 (mejor época 27, parada anticipada en la 35) y es el que usan los visores y con el que se midieron las cifras del README.

## Dónde conseguirlo

El peso **está versionado en git** en esta ruta (el `.gitignore` lo exceptúa expresamente de excluir `*.pt`); también está como asset en la Release v0.1.0:

https://github.com/mikelrh-dev/fall-monitor/releases/download/v0.1.0/best.pt

## Verificar que es el fichero exacto

Las cifras del proyecto se midieron con este fichero y no con otro. Comprueba su SHA-256 antes de usarlo:

```powershell
Get-FileHash models\best.pt -Algorithm SHA256
```

```bash
sha256sum models/best.pt
```

SHA-256 esperado: `62BB56EA4D5C3D2969BB4418CCFB99CB705412F8B87EFF5B1FA260E8494E855D`

El visor solo comprueba que el fichero existe; la verificación del hash, cuando aplica, está en los evaluadores del replay. No lo sustituyas por otro `best.pt` con el mismo nombre: los resultados dejarían de ser los medidos.

## Procedencia

La evidencia de la corrida que produjo este peso está en [`procedencia/results_n1280_split_v4_lr001_final.csv`](procedencia/results_n1280_split_v4_lr001_final.csv): métricas por época (1–35) sobre `val`, con el máximo de `mAP50-95(P)` en la época 27 (0,7762), coherente con la parada anticipada en la 35. Es seguimiento del entrenamiento, no evaluación final; las cifras de resultado del proyecto están en el README.

## Otros pesos históricos

Durante el proyecto existieron otros pesos (`yolo26s-pose.pt`, `yolo26l-pose.pt`, el peso base del cuaderno de entrenamiento). Ninguno está en este repositorio ni lo usa el runtime actual; quedan fuera a propósito.
