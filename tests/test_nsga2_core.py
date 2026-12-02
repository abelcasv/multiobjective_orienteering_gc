"""F-03: pruebas del núcleo de NSGA-II de rutas (independientes de la validación ZDT).

src/benchmarks/zdt.py tiene su propia implementación continua de NSGA-II, así que ZDT no
valida este código. Estas pruebas comprueban directamente la dominancia de Deb, la
ordenación no dominada, la distancia de aglomeración, el torneo binario y la selección
ambiental de src/algorithms/genetic_algorithm.py con casos calculados a mano.
"""
import math
import random
import unittest

import numpy as np

from src.algorithms.genetic_algorithm import (
    NSGA2Orienteering,
    binary_tournament,
    calculate_crowding_distance,
    fast_non_dominated_sort,
)
from src.core.problem import GAConfig, Individual, OrienteeringProblem

T_MAX = 480.0


def ind(score: float, tiempo: float, nombre: str = "") -> Individual:
    """Individuo con objetivos fijados a mano (sin evaluar en un problema)."""
    x = Individual([])
    x.score, x.total_time = float(score), float(tiempo)
    x.violation = max(0.0, tiempo - T_MAX)
    x.nombre = nombre  # type: ignore[attr-defined]
    return x


def _problema_sintetico() -> OrienteeringProblem:
    n = 10
    rng = np.random.default_rng(42)
    matriz = rng.uniform(5.0, 20.0, size=(n, n))
    np.fill_diagonal(matriz, 0.0)
    scores = np.array([0.0, 8, 7.5, 9, 6.5, 8.5, 7, 9.5, 6, 8])
    visitas = np.array([0.0, 30, 25, 40, 20, 35, 30, 45, 20, 30])
    return OrienteeringProblem(matriz, scores, visitas, depot_idx=0, t_max=200.0)


class TestDominanciaDeb(unittest.TestCase):
    def test_factible_domina_a_infactible(self) -> None:
        self.assertTrue(ind(1, 400).dominates(ind(50, 500)))
        self.assertFalse(ind(50, 500).dominates(ind(1, 400)))

    def test_entre_infactibles_domina_la_de_menor_violacion(self) -> None:
        self.assertTrue(ind(1, 490).dominates(ind(50, 500)))
        self.assertFalse(ind(50, 500).dominates(ind(1, 490)))

    def test_pareto_entre_factibles(self) -> None:
        self.assertTrue(ind(10, 100).dominates(ind(8, 120)))      # más puntos y menos tiempo
        self.assertTrue(ind(10, 100).dominates(ind(10, 120)))     # igual puntos, menos tiempo
        self.assertFalse(ind(10, 100).dominates(ind(12, 150)))    # compromiso: no se dominan
        self.assertFalse(ind(12, 150).dominates(ind(10, 100)))
        self.assertFalse(ind(10, 100).dominates(ind(10, 100)))    # iguales: no se dominan


class TestOrdenacionNoDominada(unittest.TestCase):
    def test_frentes_y_rangos(self) -> None:
        a, b, c, d, e = ind(10, 100, "a"), ind(12, 150, "b"), ind(8, 120, "c"), ind(6, 200, "d"), ind(20, 500, "e")
        frentes = fast_non_dominated_sort([d, e, c, b, a])
        nombres = [sorted(x.nombre for x in f) for f in frentes]
        self.assertEqual(nombres, [["a", "b"], ["c"], ["d"], ["e"]])
        self.assertEqual([a.rank, b.rank, c.rank, d.rank, e.rank], [0, 0, 1, 2, 3])

    def test_todos_no_dominados(self) -> None:
        pobl = [ind(s, t) for s, t in ((5, 50), (8, 100), (10, 200), (12, 300))]
        frentes = fast_non_dominated_sort(pobl)
        self.assertEqual(len(frentes), 1)
        self.assertEqual(len(frentes[0]), 4)


class TestDistanciaAglomeracion(unittest.TestCase):
    def test_valores_calculados_a_mano(self) -> None:
        p1, p2, p3, p4 = ind(5, 50), ind(8, 100), ind(10, 200), ind(12, 300)
        frente = [p3, p1, p4, p2]
        calculate_crowding_distance(frente)
        self.assertTrue(math.isinf(p1.crowding_distance))
        self.assertTrue(math.isinf(p4.crowding_distance))
        # Rango de puntuación 12 - 5 = 7 y de tiempo 300 - 50 = 250.
        self.assertAlmostEqual(p2.crowding_distance, (10 - 5) / 7 + (200 - 50) / 250)
        self.assertAlmostEqual(p3.crowding_distance, (12 - 8) / 7 + (300 - 100) / 250)

    def test_frentes_de_uno_o_dos_puntos_son_infinitos(self) -> None:
        for frente in ([ind(5, 50)], [ind(5, 50), ind(8, 100)]):
            calculate_crowding_distance(frente)
            self.assertTrue(all(math.isinf(x.crowding_distance) for x in frente))


class TestTorneoBinario(unittest.TestCase):
    def test_gana_el_menor_rango(self) -> None:
        x, y = ind(5, 50), ind(9, 90)
        x.rank, y.rank = 1, 0
        x.crowding_distance, y.crowding_distance = 10.0, 0.0
        self.assertIs(binary_tournament(x, y), y)
        self.assertIs(binary_tournament(y, x), y)

    def test_a_igual_rango_gana_la_mayor_aglomeracion(self) -> None:
        x, y = ind(5, 50), ind(9, 90)
        x.rank = y.rank = 0
        x.crowding_distance, y.crowding_distance = 0.2, 0.7
        self.assertIs(binary_tournament(x, y), y)
        self.assertIs(binary_tournament(y, x), y)


class TestSeleccionAmbiental(unittest.TestCase):
    def test_conserva_frentes_completos_y_trunca_por_aglomeracion(self) -> None:
        nsga = NSGA2Orienteering(_problema_sintetico(), GAConfig(population_size=4, generations=1))
        f0 = [ind(10, 100, "f0a"), ind(12, 150, "f0b")]
        # Segundo frente de tres puntos: solo cabe uno y debe ser un extremo (aglomeración infinita).
        f1 = [ind(5, 110, "f1a"), ind(8, 120, "f1b"), ind(11, 200, "f1c")]
        f2 = [ind(4, 130, "f2a")]
        elegidos = nsga._environmental_selection(f2 + f1 + f0)
        nombres = {x.nombre for x in elegidos}
        self.assertEqual(sorted(x.nombre for x in fast_non_dominated_sort(f2 + f1 + f0)[1]), ["f1a", "f1b", "f1c"])
        self.assertEqual(len(elegidos), 4)
        self.assertTrue({"f0a", "f0b"} <= nombres)
        self.assertNotIn("f2a", nombres)
        self.assertNotIn("f1b", nombres)          # el punto interior del segundo frente sale
        self.assertEqual(len(nombres & {"f1a", "f1c"}), 2)

    def test_frente_final_factible_no_dominado_y_sin_repetidos(self) -> None:
        random.seed(42)
        np.random.seed(42)
        problema = _problema_sintetico()
        frente = NSGA2Orienteering(problema, GAConfig(population_size=40, generations=40)).evolve()
        self.assertGreater(len(frente), 0)
        for x in frente:
            self.assertEqual(x.violation, 0.0)
            self.assertLessEqual(x.total_time, problema.t_max)
            self.assertFalse(any(y.dominates(x) for y in frente))
        claves = [(round(x.score, 2), round(x.total_time, 2)) for x in frente]
        self.assertEqual(len(claves), len(set(claves)))

    def test_es_reproducible_con_la_misma_semilla(self) -> None:
        resultados = []
        for _ in range(2):
            random.seed(7)
            np.random.seed(7)
            frente = NSGA2Orienteering(_problema_sintetico(), GAConfig(population_size=30, generations=30)).evolve()
            resultados.append(sorted((x.score, x.total_time, tuple(x.genes)) for x in frente))
        self.assertEqual(resultados[0], resultados[1])


if __name__ == "__main__":
    unittest.main()
