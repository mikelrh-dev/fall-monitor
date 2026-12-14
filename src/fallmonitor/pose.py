"""Adaptador de pose sobre Ultralytics.

Convierte la salida del modelo en `Detection`: caja, confianza y los 17
puntos **de la misma detección** con sus confianzas. No elige la persona,
no aplica reglas de postura y no filtra keypoints; la geometría decide
después con los umbrales del perfil.

El umbral `kconf` sigue en el perfil como umbral **local de geometría**.
Este adaptador no lo reenvía a `model.predict`: si se filtraran los puntos
aquí se perdería la confianza que la geometría necesita para decidir.

Ultralytics se importa solo al cargar pesos reales (`from_weights`), así
que el paquete y sus pruebas funcionan con dobles de modelo.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Protocol

from fallmonitor.contracts import Detection, FramePacket, Keypoint


class PoseError(RuntimeError):
    """Salida del modelo incompatible con el contrato o pesos no disponibles."""


class PoseModel(Protocol):
    """Interfaz mínima del modelo: `predict` con una imagen o un lote."""

    def predict(self, **opciones: Any) -> Any:
        """Predice detecciones para una imagen (protocolo)."""
        ...


def _a_lista(valor: object, campo: str) -> list:
    """Acepta listas, tensores y arrays sin importar numpy ni torch."""
    if valor is None:
        raise PoseError(f"la salida del modelo no contiene {campo}")
    if hasattr(valor, "cpu"):
        valor = valor.cpu()
    if hasattr(valor, "numpy"):
        valor = valor.numpy()
    if hasattr(valor, "tolist"):
        return valor.tolist()
    if isinstance(valor, (list, tuple)):
        return list(valor)
    raise PoseError(f"{campo} no es una secuencia convertible: {type(valor)!r}")


def detections_from_arrays(
    boxes_xyxy: object,
    boxes_conf: object,
    keypoints_xy: object,
    keypoints_conf: object,
) -> tuple[Detection, ...]:
    """Construye detecciones emparejando caja y puntos por índice.

    El contrato exige el mismo número de cajas y de filas de keypoints: si
    no coincide, emparejar por posición produciría puntos de otra persona.
    """
    cajas = _a_lista(boxes_xyxy, "boxes.xyxy")
    confianzas_cajas = _a_lista(boxes_conf, "boxes.conf")
    puntos = _a_lista(keypoints_xy, "keypoints.xy")
    confianzas_puntos = _a_lista(keypoints_conf, "keypoints.conf")

    if not (len(cajas) == len(confianzas_cajas) == len(puntos) == len(confianzas_puntos)):
        raise PoseError(
            "caja y puntos deben venir de la misma detección: "
            f"{len(cajas)} cajas, {len(confianzas_cajas)} confianzas de caja, "
            f"{len(puntos)} filas de puntos, {len(confianzas_puntos)} "
            "confianzas de punto"
        )

    detecciones: list[Detection] = []
    for indice, (caja, confianza_caja, fila_puntos, fila_confianzas) in enumerate(
        zip(cajas, confianzas_cajas, puntos, confianzas_puntos)
    ):
        if len(caja) != 4:
            raise PoseError(
                f"detección {indice}: la caja debe tener 4 coordenadas, "
                f"no {len(caja)}"
            )
        if len(fila_puntos) != 17 or len(fila_confianzas) != 17:
            raise PoseError(
                f"detección {indice}: se esperaban 17 keypoints con 17 "
                f"confianzas, no {len(fila_puntos)} y {len(fila_confianzas)}"
            )

        keypoints: list[Keypoint] = []
        for punto_indice, (punto, confianza_punto) in enumerate(
            zip(fila_puntos, fila_confianzas)
        ):
            if len(punto) != 2:
                raise PoseError(
                    f"detección {indice}, keypoint {punto_indice}: se "
                    f"esperaban coordenadas (x, y), no {len(punto)} valores"
                )
            keypoints.append(
                Keypoint(
                    x=float(punto[0]),
                    y=float(punto[1]),
                    confidence=float(confianza_punto),
                )
            )

        detecciones.append(
            Detection(
                bbox=tuple(float(valor) for valor in caja),
                confidence=float(confianza_caja),
                keypoints=tuple(keypoints),
            )
        )

    return tuple(detecciones)


def predict_options(
    source: object,
    *,
    conf: float,
    imgsz: int,
    device: str,
    iou: float | None = None,
    max_det: int | None = None,
) -> dict[str, object]:
    """Opciones exactas que recibe `model.predict`, sin `kconf`.

    Se expone como función para poder verificar los argumentos con
    `ultralytics.cfg.get_cfg` sin cargar pesos ni ejecutar inferencia.
    """
    options: dict[str, object] = {
        "source": source,
        "imgsz": imgsz,
        "conf": conf,
        "device": device,
        "verbose": False,
    }
    if iou is not None:
        options["iou"] = iou
    if max_det is not None:
        options["max_det"] = max_det
    return options


class PoseAdapter:
    """Ejecuta el modelo sobre un `FramePacket` y valida su salida."""

    def __init__(self, modelo: PoseModel) -> None:
        self._modelo = modelo

    @classmethod
    def from_weights(cls, pesos: str | Path, **opciones: Any) -> "PoseAdapter":
        """Carga un peso **local**. No descarga nada por nombre."""
        ruta = Path(pesos)
        if not ruta.is_file():
            raise PoseError(f"no existe el peso local: {ruta}")

        from ultralytics import YOLO

        return cls(YOLO(str(ruta), **opciones))

    def detect(
        self,
        paquete: FramePacket,
        *,
        conf: float,
        imgsz: int,
        device: str,
        iou: float | None = None,
        max_det: int | None = None,
    ) -> tuple[Detection, ...]:
        """Detecta personas en un FramePacket y devuelve las Detection."""
        if paquete.image is None:
            raise PoseError(
                f"el frame {paquete.frame_id} no transporta imagen; no se "
                "fabrica una detección"
            )

        resultados = self._modelo.predict(
            **predict_options(
                paquete.image,
                conf=conf,
                imgsz=imgsz,
                device=device,
                iou=iou,
                max_det=max_det,
            )
        )
        if resultados is None:
            raise PoseError("el modelo no devolvió resultados")

        lista = list(resultados)
        if len(lista) != 1:
            raise PoseError(
                "se esperaba un resultado para una sola imagen (lote 1) y "
                f"llegaron {len(lista)}"
            )

        resultado = lista[0]
        cajas = getattr(resultado, "boxes", None)
        puntos = getattr(resultado, "keypoints", None)

        if cajas is None or len(_a_lista(cajas.xyxy, "boxes.xyxy")) == 0:
            return ()
        if puntos is None:
            raise PoseError(
                "hay cajas pero no keypoints: la salida no describe postura"
            )

        return detections_from_arrays(
            boxes_xyxy=cajas.xyxy,
            boxes_conf=cajas.conf,
            keypoints_xy=puntos.xy,
            keypoints_conf=puntos.conf,
        )

    def detect_batch(
        self,
        paquetes: list[FramePacket],
        *,
        conf: float,
        imgsz: int,
        device: str,
        iou: float | None = None,
        max_det: int | None = None,
    ) -> list[tuple[Detection, ...]]:
        """Predice un lote y mantiene la correspondencia posicional de Ultralytics."""
        if not paquetes:
            return []
        imagenes = [paquete.image for paquete in paquetes]
        for paquete in paquetes:
            if paquete.image is None:
                raise PoseError(
                    f"el frame {paquete.frame_id} no transporta imagen; no se "
                    "fabrica una detección"
                )

        resultados = self._modelo.predict(
            **predict_options(
                imagenes,
                conf=conf,
                imgsz=imgsz,
                device=device,
                iou=iou,
                max_det=max_det,
            ),
            batch=len(paquetes),
        )
        if resultados is None:
            raise PoseError("el modelo no devolvió resultados para el lote")
        lista = list(resultados)
        if len(lista) != len(paquetes):
            raise PoseError(
                f"se esperaban {len(paquetes)} resultados para el lote y "
                f"llegaron {len(lista)}"
            )

        predicciones = []
        for resultado in lista:
            cajas = getattr(resultado, "boxes", None)
            puntos = getattr(resultado, "keypoints", None)
            if cajas is None or len(_a_lista(cajas.xyxy, "boxes.xyxy")) == 0:
                predicciones.append(())
                continue
            if puntos is None:
                raise PoseError(
                    "hay cajas pero no keypoints: la salida no describe postura"
                )
            predicciones.append(
                detections_from_arrays(
                    boxes_xyxy=cajas.xyxy,
                    boxes_conf=cajas.conf,
                    keypoints_xy=puntos.xy,
                    keypoints_conf=puntos.conf,
                )
            )
        return predicciones
