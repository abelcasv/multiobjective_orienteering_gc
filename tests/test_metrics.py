"""F-01 (irregularidad del espaciado) y F-07 (test de Wilcoxon sin cambios silenciosos de prueba)."""
import math
import unittest


from src.core import metrics
from src.core.metrics import calcular_irregularidad_espaciado


class TestIrregularidadEspaciado(unittest.TestCase):
    def test_huecos_iguales_valen_cero(self) -> None:
        self.assertAlmostEqual(calcular_irregularidad_espaciado([(0, 0), (3, 4), (6, 8), (9, 12)]), 0.0)

    def test_valor_conocido(self) -> None:
        # Huecos 1 y 3 (media 2): (|1-2| + |3-2|) / (2 * 2) = 0,5.
        self.assertAlmostEqual(calcular_irregularidad_espaciado([(0, 0), (1, 0), (4, 0)]), 0.5)

    def test_ordena_por_tiempo(self) -> None:
        self.assertAlmostEqual(calcular_irregularidad_espaciado([(4, 0), (0, 0), (1, 0)]), 0.5)

    def test_casos_degenerados(self) -> None:
        self.assertEqual(calcular_irregularidad_espaciado([]), 0.0)
        self.assertEqual(calcular_irregularidad_espaciado([(10, 5)]), 0.0)
        self.assertEqual(calcular_irregularidad_espaciado([(10, 5), (10, 5)]), 0.0)

    def test_no_existe_la_funcion_spread(self) -> None:
        self.assertFalse(hasattr(metrics, "calcular_spread"))


if __name__ == "__main__":
    unittest.main()
