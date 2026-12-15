"""Sondeo de webcam local para el lanzador automático.

Imprime en stdout únicamente el primer índice de OpenCV que entrega un
fotograma real (0 si funciona, como en el PC ya verificado), para que el
bat pueda pasarlo a ``--camara-indice``. Si ningún índice entrega frames,
no imprime nada por stdout, deja el aviso en stderr y sale con código 2.
"""

from __future__ import annotations

import argparse
import sys


def primer_indice_con_frame(maximo=3, abrir=None, intentos=3):
    """Primer índice entre 0 y ``maximo`` que abre y entrega un fotograma.

    ``abrir`` es inyectable para poder probar el sondeo sin cámara real.
    Cada captura probada se libera siempre, acierte o falle.
    """
    if abrir is None:
        import cv2
        import sys

        if sys.platform == "win32":
            abrir = lambda indice: cv2.VideoCapture(indice, cv2.CAP_DSHOW)
        else:
            abrir = cv2.VideoCapture
    for indice in range(maximo + 1):
        captura = abrir(indice)
        try:
            if not captura.isOpened():
                continue
            for _ in range(intentos):
                correcto, frame = captura.read()
                if correcto and frame is not None:
                    return indice
        finally:
            captura.release()
    return None


def main(argv=None, abrir=None):
    parser = argparse.ArgumentParser(
        description="Imprime el primer índice de webcam que entrega frames."
    )
    parser.add_argument(
        "--maximo",
        type=int,
        default=3,
        help="índice máximo a probar, inclusive (por defecto, 3)",
    )
    args = parser.parse_args(argv)
    indice = primer_indice_con_frame(maximo=args.maximo, abrir=abrir)
    if indice is None:
        print(
            "error: ninguna webcam local entregó frames en los índices "
            f"0..{args.maximo}; revisa los permisos de Windows, que ninguna "
            "otra aplicación la esté usando y que la cámara esté conectada",
            file=sys.stderr,
        )
        return 2
    print(indice)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
