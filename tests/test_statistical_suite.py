"""F-02: protocolo de semillas de la batería estadística.

Cada par (algoritmo, semilla) se ejecuta de forma aislada: random y NumPy se reinician con la
semilla justo antes de cada algoritmo. Se comprueba la reproducción aislada, la independencia
del orden, la consistencia entre ejecuciones, la correspondencia entre el CSV y el JSON y el
presupuesto de 20.100 evaluaciones.
"""
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from src.algorithms.epsilon_constraint import EpsilonConstraintGA
from src.algorithms.genetic_algorithm import NSGA2Orienteering
from src.algorithms.greedy_algorithm import GreedyOrienteering
from src.algorithms.random_search import RandomSearchOrienteering
from src.algorithms.weighted_sum import WeightedSumGA
from src.benchmarks import statistical_suite as suite
from src.core.metrics import resumen_estadistico, test_wilcoxon
from src.core.problem import GAConfig, OrienteeringProblem


def _problema() -> OrienteeringProblem:
    n = 12
    rng = np.random.default_rng(3)
    matriz = rng.uniform(5.0, 25.0, size=(n, n))
    np.fill_diagonal(matriz, 0.0)
    scores = np.concatenate([[0.0], rng.integers(5, 11, size=n - 1)]).astype(float)
    visitas = np.concatenate([[0.0], rng.choice([20, 30, 45, 60], size=n - 1)]).astype(float)
    return OrienteeringProblem(matriz, scores, visitas, depot_idx=0, t_max=240.0)


def _pts(front):
    return [(x.total_time, x.score) for x in front]


# Presupuestos reducidos para que las pruebas sean rápidas.
RAPIDOS = {
    "NSGA-II": lambda p: _pts(NSGA2Orienteering(p, GAConfig(population_size=20, generations=10)).evolve()),
    "Greedy": suite.EJECUTORES["Greedy"],
    "Random Search": lambda p: _pts(RandomSearchOrienteering(p, total_evaluations=300).run()),
    "Weighted Sum": lambda p: _pts(WeightedSumGA(p, pop_size=10, generations=5, weights=[0.3, 0.7]).run()),
    "Epsilon-Constraint": lambda p: _pts(EpsilonConstraintGA(p, pop_size=10, generations=5,
                                                             epsilons=[120.0, 240.0]).run()),
}
SEMILLAS = [1, 2, 3]


class TestProtocoloSemillas(unittest.TestCase):
    def setUp(self) -> None:
        self.p = _problema()

    def test_reproduccion_aislada(self) -> None:
        for algo in suite.ALGORITMOS:
            with self.subTest(algo=algo):
                r1 = suite.ejecutar_algoritmo(algo, self.p, 42, RAPIDOS)
                r2 = suite.ejecutar_algoritmo(algo, self.p, 42, RAPIDOS)
                self.assertEqual(r1["hipervolumen"], r2["hipervolumen"])
                self.assertEqual(r1["irregularidad_espaciado"], r2["irregularidad_espaciado"])
                self.assertEqual(r1["evaluaciones"], r2["evaluaciones"])

    def test_independiente_del_orden_de_los_algoritmos(self) -> None:
        aislado = {a: suite.ejecutar_algoritmo(a, self.p, 7, RAPIDOS)["hipervolumen"] for a in suite.ALGORITMOS}
        for orden in (suite.ALGORITMOS, list(reversed(suite.ALGORITMOS))):
            with self.subTest(orden=orden[0]):
                tras_otros = {a: suite.ejecutar_algoritmo(a, self.p, 7, RAPIDOS)["hipervolumen"] for a in orden}
                self.assertEqual(tras_otros, aislado)

    def test_consistencia_entre_ejecuciones_y_csv_igual_al_json(self) -> None:
        with tempfile.TemporaryDirectory() as d1, tempfile.TemporaryDirectory() as d2:
            s1 = suite.run_statistical_benchmark(SEMILLAS, self.p, Path(d1), ejecutores=RAPIDOS, plot=False)
            s2 = suite.run_statistical_benchmark(list(reversed(SEMILLAS)), self.p, Path(d2),
                                                 algorithms=list(reversed(suite.ALGORITMOS)),
                                                 ejecutores=RAPIDOS, plot=False)
            csv1 = pd.read_csv(Path(d1) / "resultados_estadisticos_semillas.csv")
            csv2 = pd.read_csv(Path(d2) / "resultados_estadisticos_semillas.csv")
            claves = ["algoritmo", "semilla"]
            cols = ["hipervolumen", "irregularidad_espaciado", "evaluaciones"]
            pd.testing.assert_frame_equal(csv1.sort_values(claves)[claves + cols].reset_index(drop=True),
                                          csv2.sort_values(claves)[claves + cols].reset_index(drop=True))
            for algo in suite.ALGORITMOS:
                self.assertEqual(s1["algoritmos"][algo]["hipervolumen"], s2["algoritmos"][algo]["hipervolumen"])
                self.assertEqual(s1["algoritmos"][algo]["test_wilcoxon_vs_nsga2"],
                                 s2["algoritmos"][algo]["test_wilcoxon_vs_nsga2"])

            with open(Path(d1) / "resumen_estadistico.json", encoding="utf-8") as f:
                js = json.load(f)["algoritmos"]
            self.assertEqual(sorted(csv1["semilla"].unique()), SEMILLAS)
            ref = csv1[csv1["algoritmo"] == "NSGA-II"].sort_values("semilla")["hipervolumen"].tolist()
            for algo in suite.ALGORITMOS:
                sub = csv1[csv1["algoritmo"] == algo].sort_values("semilla")
                self.assertEqual(len(sub), len(SEMILLAS))
                for m in ("hipervolumen", "irregularidad_espaciado", "evaluaciones"):
                    esperado = resumen_estadistico(sub[m].tolist())
                    for k, v in esperado.items():
                        self.assertAlmostEqual(js[algo][m][k], v, places=9)
                if algo != "NSGA-II":
                    self.assertEqual(js[algo]["test_wilcoxon_vs_nsga2"],
                                     test_wilcoxon(ref, sub["hipervolumen"].tolist()))

    def test_greedy_es_determinista_y_se_comprueba(self) -> None:
        hv = {suite.ejecutar_algoritmo("Greedy", self.p, s, RAPIDOS)["hipervolumen"] for s in (1, 2, 99)}
        self.assertEqual(len(hv), 1)
        roto = pd.DataFrame({"algoritmo": ["Greedy", "Greedy"], "hipervolumen": [1.0, 2.0]})
        with self.assertRaises(RuntimeError):
            suite._comprobar_greedy_determinista(roto)

    def test_presupuesto_de_20100_evaluaciones(self) -> None:
        for algo in ("NSGA-II", "Random Search", "Weighted Sum", "Epsilon-Constraint"):
            with self.subTest(algo=algo):
                self.assertEqual(suite.ejecutar_algoritmo(algo, self.p, 42)["evaluaciones"], 20100)
        self.assertEqual(len(suite.SEMILLAS), 15)
        self.assertEqual(len(set(suite.SEMILLAS)), 15)

    def test_greedy_construye_una_ruta_por_presupuesto(self) -> None:
        # 60, 75, ..., t_max: (240 - 60) / 15 + 1 = 13 rutas completas, sin Individual.evaluate.
        with suite._contar_evaluaciones() as n:
            GreedyOrienteering(self.p).generate_greedy_front(step_minutes=15.0)
        self.assertEqual(n[0], 0)


if __name__ == "__main__":
    unittest.main()
