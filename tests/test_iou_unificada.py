"""Equivalencia de la IoU unificada con la copia local retirada (oleada 4)."""

import unittest

from fallmonitor.reglas.postura import intersection_over_union


def _iou_local_retirada(first, second):
    left = max(first[0], second[0])
    top = max(first[1], second[1])
    right = min(first[2], second[2])
    bottom = min(first[3], second[3])
    intersection = max(0.0, right - left) * max(0.0, bottom - top)
    area_first = (first[2] - first[0]) * (first[3] - first[1])
    area_second = (second[2] - second[0]) * (second[3] - second[1])
    union = area_first + area_second - intersection
    return intersection / union if union > 0 else 0.0


class IouUnificadaTest(unittest.TestCase):
    CASOS = [
        ((0, 0, 10, 10), (0, 0, 10, 10)),
        ((0, 0, 10, 10), (20, 20, 30, 30)),
        ((0, 0, 0, 0), (0, 0, 10, 10)),
        ((0, 0, 10, 10), (5, 0, 15, 10)),
        ((0, 0, 10, 10), (10, 10, 20, 20)),
        ((10, 10, 0, 0), (0, 0, 10, 10)),
        ((0, 0, 10, -10), (0, 0, 10, 10)),
        ((-5, -5, 5, 5), (-5, -5, 5, 5)),
    ]

    def test_casos_degenerados_equivalen_a_la_copia_local_retirada(self):
        for first, second in self.CASOS:
            with self.subTest(first=first, second=second):
                self.assertEqual(
                    _iou_local_retirada(first, second),
                    intersection_over_union(first, second),
                )


if __name__ == "__main__":
    unittest.main()
