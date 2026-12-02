"""F-01 (irregularidad del espaciado) y F-07 (test de Wilcoxon sin cambios silenciosos de prueba)."""
import math
import unittest

import pandas as pd
from scipy import stats

from src.core import metrics
from src.core.metrics import calcular_irregularidad_espaciado, test_wilcoxon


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


class TestWilcoxon(unittest.TestCase):
    A = [11.0, 12.5, 10.2, 13.1, 12.0, 11.7, 12.9, 10.8, 11.1, 12.2, 13.5, 10.1, 11.9, 12.7, 10.6]
    B = [10.0, 11.0, 10.5, 12.0, 11.2, 10.9, 12.1, 10.0, 10.8, 11.0, 12.4, 10.3, 11.4, 12.0, 9.9]

    def test_muestras_validas_coinciden_con_scipy(self) -> None:
        res = test_wilcoxon(self.A, self.B)
        ref = stats.wilcoxon(self.A, self.B, alternative="two-sided")
        self.assertAlmostEqual(res["p_value"], float(ref.pvalue))
        self.assertAlmostEqual(res["statistic"], float(ref.statistic))
        self.assertEqual(res["n_pares"], 15)
        self.assertEqual(res["n_diferencias_nulas"], 0)

    def test_metodo_exacto_sin_empates(self) -> None:
        a = list(range(1, 16))
        b = [x - 0.1 * (i + 1) for i, x in enumerate(a)]  # diferencias distintas y positivas
        res = test_wilcoxon(a, b)
        self.assertEqual(res["metodo"], "exacto")
        self.assertAlmostEqual(res["p_value"], 2 / 2 ** 15)  # p mínimo exacto con n = 15

    def test_empates_usan_aproximacion_normal(self) -> None:
        a = [5.0] * 8 + [6.0] * 7
        b = [4.0] * 15
        res = test_wilcoxon(a, b)
        self.assertTrue(res["empates_en_rangos"])
        self.assertEqual(res["metodo"], "aproximacion_normal")
        self.assertAlmostEqual(res["p_value"], float(stats.wilcoxon(a, b).pvalue))

    def test_diferencias_nulas_se_descartan_y_se_informa(self) -> None:
        a = self.A[:]
        b = self.B[:]
        b[0] = a[0]
        res = test_wilcoxon(a, b)
        self.assertEqual(res["n_diferencias_nulas"], 1)
        self.assertEqual(res["metodo"], "aproximacion_normal")
        self.assertAlmostEqual(res["p_value"], float(stats.wilcoxon(a, b).pvalue))

    def test_todas_las_diferencias_nulas(self) -> None:
        res = test_wilcoxon([1.0, 2.0, 3.0], [1.0, 2.0, 3.0])
        self.assertEqual(res["p_value"], 1.0)
        self.assertEqual(res["metodo"], "sin_diferencias")
        self.assertFalse(res["significant_at_005"])

    def test_tamanos_distintos_lanzan_error(self) -> None:
        with self.assertRaises(ValueError):
            test_wilcoxon([1.0, 2.0, 3.0], [1.0, 2.0])

    def test_datos_invalidos_lanzan_error(self) -> None:
        for a, b in (([], []), ([1.0, math.nan], [1.0, 2.0]), ([1.0, math.inf], [1.0, 2.0]),
                     ([[1.0, 2.0]], [[1.0, 2.0]])):
            with self.subTest(a=a):
                with self.assertRaises(ValueError):
                    test_wilcoxon(a, b)

    def test_nunca_usa_ranksums(self) -> None:
        import inspect
        self.assertNotIn("ranksums", inspect.getsource(metrics))

    def test_reproduce_los_p_valores_anteriores_de_nsga2_frente_a_greedy(self) -> None:
        """La corrección no cambia los valores p cuando Wilcoxon se ejecutaba bien.

        NSGA-II y Greedy no cambian con el nuevo protocolo de semillas, así que su contraste
        debe dar lo mismo que en la versión auditada (7d7ec12): 6,369922e-04 en Santa Catalina
        (con empates, aproximación normal) y 6,103516e-05 en Lopesan (exacto).
        """
        esperado = {"santa_catalina": (6.369922e-04, "aproximacion_normal"),
                    "lopesan_villa_del_conde": (6.103516e-05, "exacto")}
        for escenario, (p, metodo) in esperado.items():
            df = pd.read_csv(f"output/{escenario}/resultados_estadisticos_semillas.csv")
            hv = {a: df[df["algoritmo"] == a].sort_values("semilla")["hipervolumen"].tolist()
                  for a in ("NSGA-II", "Greedy")}
            res = test_wilcoxon(hv["NSGA-II"], hv["Greedy"])
            with self.subTest(escenario=escenario):
                self.assertAlmostEqual(res["p_value"], p, delta=1e-9)
                self.assertEqual(res["metodo"], metodo)


if __name__ == "__main__":
    unittest.main()
