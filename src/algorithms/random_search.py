from typing import List, Tuple
import random
from ..core.problem import OrienteeringProblem, Individual


class RandomSearchOrienteering:
    """Búsqueda aleatoria: muestrea rutas de 2 a 10 POIs y se queda con las no dominadas.

    Con menos de 2 candidatos el tamaño se ajusta a los disponibles: con uno solo se evalúa
    la ruta de una parada y sin candidatos se devuelve una lista vacía sin evaluar nada.

    No aplica la visita obligatoria (``mandatory_node``): no repara las rutas, así que una
    ruta muestreada puede no incluirla. Solo excluye los lugares prohibidos, a través de
    ``available_nodes()``. Por eso solo se usa sin preferencias, como línea base de la
    batería estadística (``src/benchmarks/statistical_suite.py``).
    """

    MIN_SIZE = 2
    MAX_SIZE = 10

    def __init__(self, problem: OrienteeringProblem, total_evaluations: int = 20000):
        self.problem = problem
        self.total_evaluations = total_evaluations
        self.candidates = problem.available_nodes()

    def _sample_individual(self) -> Individual:
        max_size = min(self.MAX_SIZE, len(self.candidates))
        min_size = min(self.MIN_SIZE, max_size)
        size = random.randint(min_size, max_size)
        genes = random.sample(self.candidates, size)
        ind = Individual(genes)
        ind.evaluate(self.problem)
        return ind

    def run(self) -> List[Individual]:
        if not self.candidates:
            return []
        all_feasible: List[Individual] = []
        for _ in range(self.total_evaluations):
            ind = self._sample_individual()
            if ind.violation == 0 and ind.genes:
                all_feasible.append(ind)
        return self._filter_pareto(all_feasible)

    def _filter_pareto(self, individuals: List[Individual]) -> List[Individual]:
        pareto = [c for c in individuals if not any(o.dominates(c) for o in individuals)]
        unique: List[Individual] = []
        for ind in pareto:
            if not any(p.score == ind.score and p.total_time == ind.total_time for p in unique):
                unique.append(ind)
        unique.sort(key=lambda ind: ind.total_time)
        return unique
