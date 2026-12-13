"""Representación geométrica corporal única (C4) sobre rasgos_pose.

Una sola extracción (`caracteristicas_cuerpo`) alimenta a los consumidores
de caídas (clasificador) y de permanencia (evaluador geométrico) conservando
cada uno sus umbrales y decisiones independientes. Este módulo no decide
posturas: solo representa el cuerpo con la misma geometría para todos.
"""

from dataclasses import dataclass

from fallmonitor.contracts import Detection
from fallmonitor.reglas.rasgos_pose import PoseFeatures, extract_pose_features


@dataclass(frozen=True)
class CaracteristicasCuerpo:
    rasgos: PoseFeatures
    angulo_tronco_deg: float | None
    longitud_torso_px: float | None
    fraccion_keypoints_fiables: float


def caracteristicas_cuerpo(
    detection: Detection, *, confidence_threshold: float = 0.15
) -> CaracteristicasCuerpo:
    """Geometría corporal compartida (ángulos/longitudes vía rasgos_pose)."""
    rasgos = extract_pose_features(detection, confidence_threshold=confidence_threshold)
    angulos = [a for a in (rasgos.left.trunk_angle_deg, rasgos.right.trunk_angle_deg)
               if a is not None]
    torsos = [t for t in (rasgos.left.torso_length_px, rasgos.right.torso_length_px)
              if t is not None]
    fiables = sum(1 for kp in detection.keypoints
                  if kp.confidence >= confidence_threshold)
    return CaracteristicasCuerpo(
        rasgos=rasgos,
        angulo_tronco_deg=(sum(angulos) / len(angulos) if angulos else None),
        longitud_torso_px=(sum(torsos) / len(torsos) if torsos else None),
        fraccion_keypoints_fiables=(fiables / len(detection.keypoints)
                                     if detection.keypoints else 0.0),
    )
