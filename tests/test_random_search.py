"""F-05: Random Search con 0, 1, 2 y más candidatos."""
import random
import unittest
from typing import List, Optional

import numpy as np

from src.algorithms.random_search import RandomSearchOrienteering
from src.core.problem import Individual, OrienteeringProblem


def _problema(permitidos: List[int], t_max: float = 300.0) -> OrienteeringProblem:
    n = 10
    rng = np.random.default_rng(7)
    matriz = rng.uniform(5.0, 20.0, size=(n, n))
    np.fill_diagonal(matriz, 0.0)
    scores = np.array([0.0, 8, 7, 9, 6, 8, 7, 9, 6, 8], dtype=float)
    visitas = np.array([0.0, 30, 25, 40, 20, 35, 30, 45, 20, 30], dtype=float)
    prohibidos = [i for i in range(1, n) if i not in permitidos]
    return OrienteeringProblem(matriz, scores, visitas, depot_idx=0, t_max=t_max, forbidden_nodes=prohibidos)


class _Contador:
    def __enter__(self) -> "_Contador":
        self.n = 0
        self._orig = Individual.evaluate
        contador = self

        def evaluate(ind: Individual, problem: OrienteeringProblem) -> None:
            contador.n += 1
            contador._orig(ind, problem)

        Individual.evaluate = evaluate  # type: ignore[method-assign]
        return self

    def __exit__(self, *exc: object) -> None:
        Individual.evaluate = self._orig  # type: ignore[method-assign]


def _version_anterior(problem: OrienteeringProblem, total: int) -> List[Individual]:
    """Muestreo de la versión anterior (solo válido con 2 o más candidatos)."""
    rs = RandomSearchOrienteering(problem, total_evaluations=total)
    factibles = []
    for _ in range(total):
        genes = random.sample(rs.candidates, random.randint(2, min(10, len(rs.candidates))))
        ind = Individual(genes)
        ind.evaluate(problem)
        if ind.violation == 0 and ind.genes:
            factibles.append(ind)
    return rs._filter_pareto(factibles)


class TestRandomSearchInstanciasPequenas(unittest.TestCase):
    def _run(self, permitidos: List[int], total: int = 200, t_max: float = 300.0,
             seed: Optional[int] = 3) -> List[Individual]:
        random.seed(seed)
        return RandomSearchOrienteering(_problema(permitidos, t_max), total_evaluations=total).run()

    def test_cero_candidatos_devuelve_lista_vacia_sin_evaluar(self) -> None:
        with _Contador() as c:
            frente = self._run([])
        self.assertEqual(frente, [])
        self.assertEqual(c.n, 0)

    def test_un_candidato_se_evalua(self) -> None:
        with _Contador() as c:
            frente = self._run([4], total=50)
        self.assertEqual(c.n, 50)
        self.assertEqual([ind.genes for ind in frente], [[4]])
        self.assertGreater(frente[0].total_time, 0.0)

    def test_un_candidato_que_no_cabe(self) -> None:
        self.assertEqual(self._run([7], total=20, t_max=10.0), [])

    def test_dos_candidatos(self) -> None:
        frente = self._run([2, 5], total=50)
        self.assertGreater(len(frente), 0)
        for ind in frente:
            self.assertEqual(sorted(ind.genes), [2, 5])
            self.assertEqual(ind.violation, 0.0)

    def test_muchos_candidatos_igual_que_la_version_anterior(self) -> None:
        permitidos = list(range(1, 10))
        for seed in (1, 42, 2048):
            with self.subTest(seed=seed):
                random.seed(seed)
                antes = _version_anterior(_problema(permitidos), 500)
                ahora = self._run(permitidos, total=500, seed=seed)
                self.assertEqual([ind.genes for ind in ahora], [ind.genes for ind in antes])
                for ind in ahora:
                    self.assertTrue(2 <= len(ind.genes) <= 9)


if __name__ == "__main__":
    unittest.main()
