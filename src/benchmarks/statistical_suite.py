import json
import time
from contextlib import contextmanager
from pathlib import Path
import argparse
from typing import Any, Callable, Dict, Iterator, List, Optional, Tuple
import random
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

try:
    from ..core.problem import OrienteeringProblem, GAConfig, Individual
    from ..core.metrics import (
        calcular_hipervolumen,
        calcular_irregularidad_espaciado,
        test_wilcoxon,
        resumen_estadistico,
    )
    from ..algorithms.genetic_algorithm import NSGA2Orienteering
    from ..algorithms.greedy_algorithm import GreedyOrienteering
    from ..algorithms.random_search import RandomSearchOrienteering
    from ..algorithms.weighted_sum import WeightedSumGA
    from ..algorithms.epsilon_constraint import EpsilonConstraintGA
    from ..pipeline import ESCENARIOS, load_distance_matrix, create_problem_instance, scenario_output_dir
except (ImportError, ValueError):
    import sys
    sys.path.append(str(Path(__file__).resolve().parent.parent.parent))
    from src.core.problem import OrienteeringProblem, GAConfig, Individual
    from src.core.metrics import (
        calcular_hipervolumen,
        calcular_irregularidad_espaciado,
        test_wilcoxon,
        resumen_estadistico,
    )
    from src.algorithms.genetic_algorithm import NSGA2Orienteering
    from src.algorithms.greedy_algorithm import GreedyOrienteering
    from src.algorithms.random_search import RandomSearchOrienteering
    from src.algorithms.weighted_sum import WeightedSumGA
    from src.algorithms.epsilon_constraint import EpsilonConstraintGA
    from src.pipeline import ESCENARIOS, load_distance_matrix, create_problem_instance, scenario_output_dir

BASE_DIR = Path(__file__).resolve().parent.parent.parent

SEMILLAS: List[int] = [42, 101, 203, 314, 456, 578, 619, 723, 831, 954, 1024, 1234, 2048, 3072, 4096]
ALGORITMOS: List[str] = ["NSGA-II", "Greedy", "Random Search", "Weighted Sum", "Epsilon-Constraint"]
METRICAS: List[str] = ["hipervolumen", "irregularidad_espaciado", "evaluaciones", "tiempo_segundos"]

# Cada función recibe el problema y devuelve los puntos (tiempo, puntuación) del frente obtenido.
# Los cuatro métodos estocásticos usan 20.100 evaluaciones de la función objetivo:
#   NSGA-II: 100 + 100 x 200; Random Search: 20.100; Weighted Sum y Epsilon-Constraint:
#   10 x (30 + 30 x 66). Greedy es determinista y no tiene presupuesto equiparado.
Ejecutor = Callable[[OrienteeringProblem], List[Tuple[float, float]]]


def _pts(individuals: List[Individual]) -> List[Tuple[float, float]]:
    return [(ind.total_time, ind.score) for ind in individuals]


EJECUTORES: Dict[str, Ejecutor] = {
    "NSGA-II": lambda p: _pts(NSGA2Orienteering(p, GAConfig(population_size=100, generations=200)).evolve()),
    "Greedy": lambda p: [(s["total_time"], s["score"])
                         for s in GreedyOrienteering(p).generate_greedy_front(step_minutes=15.0)],
    "Random Search": lambda p: _pts(RandomSearchOrienteering(p, total_evaluations=20100).run()),
    "Weighted Sum": lambda p: _pts(WeightedSumGA(p, pop_size=30, generations=66).run()),
    "Epsilon-Constraint": lambda p: _pts(EpsilonConstraintGA(p, pop_size=30, generations=66).run()),
}


@contextmanager
def _contar_evaluaciones() -> Iterator[List[int]]:
    """Cuenta las llamadas a Individual.evaluate (evaluaciones de la función objetivo)."""
    contador = [0]
    original = Individual.evaluate

    def evaluate(self: Individual, problem: OrienteeringProblem) -> None:
        contador[0] += 1
        original(self, problem)

    Individual.evaluate = evaluate  # type: ignore[method-assign]
    try:
        yield contador
    finally:
        Individual.evaluate = original  # type: ignore[method-assign]


def ejecutar_algoritmo(
    algo_name: str,
    problem: OrienteeringProblem,
    seed: int,
    ejecutores: Optional[Dict[str, Ejecutor]] = None,
) -> Dict[str, Any]:
    """Ejecuta un par (algoritmo, semilla) de forma aislada.

    random y NumPy se reinician con `seed` justo antes de ejecutar el algoritmo, así que el
    resultado no depende de qué se ejecutó antes ni del orden de los algoritmos. Todos los
    algoritmos reciben la misma semilla en cada réplica, lo que mantiene el emparejamiento por
    semilla del test de Wilcoxon.
    """
    ejecutor = (ejecutores or EJECUTORES)[algo_name]
    random.seed(seed)
    np.random.seed(seed)
    t0 = time.perf_counter()
    with _contar_evaluaciones() as evals:
        pts = ejecutor(problem)
    elapsed = time.perf_counter() - t0
    return {
        "semilla": seed,
        "algoritmo": algo_name,
        "hipervolumen": calcular_hipervolumen(pts, ref_point=(problem.t_max, 0.0)),
        "irregularidad_espaciado": calcular_irregularidad_espaciado(pts),
        "evaluaciones": evals[0],
        "tiempo_segundos": elapsed,
    }


def _build_summary_report(algorithms: List[str], records: pd.DataFrame) -> Dict[str, Any]:
    """Resumen agregado calculado a partir de los registros por semilla (mismo orden de semillas)."""
    summary: Dict[str, Any] = {"algoritmos": {}}
    by_algo = {a: records[records["algoritmo"] == a].sort_values("semilla") for a in algorithms}
    hv_ref = by_algo["NSGA-II"]["hipervolumen"].tolist()
    seeds_ref = by_algo["NSGA-II"]["semilla"].tolist()
    for algo in algorithms:
        df = by_algo[algo]
        if df["semilla"].tolist() != seeds_ref:
            raise ValueError(f"{algo} no tiene las mismas semillas que NSGA-II: no se puede emparejar.")
        summary["algoritmos"][algo] = {
            **{m: resumen_estadistico(df[m].tolist()) for m in METRICAS},
            "test_wilcoxon_vs_nsga2": (test_wilcoxon(hv_ref, df["hipervolumen"].tolist())
                                       if algo != "NSGA-II" else None),
        }
    return summary


def _comprobar_greedy_determinista(records: pd.DataFrame) -> None:
    greedy = records[records["algoritmo"] == "Greedy"]
    if not greedy.empty and greedy["hipervolumen"].nunique() > 1:
        raise RuntimeError("Greedy debería ser determinista y ha dado hipervolúmenes distintos.")


def run_statistical_benchmark(
    seeds: List[int],
    problem: OrienteeringProblem,
    output_dir: Path,
    algorithms: Optional[List[str]] = None,
    ejecutores: Optional[Dict[str, Ejecutor]] = None,
    plot: bool = True,
) -> Dict[str, Any]:
    algorithms = algorithms or ALGORITMOS
    print(f"--> Iniciando batería estadística con {len(seeds)} semillas independientes...")
    raw_records: List[Dict[str, Any]] = []
    for seed in seeds:
        print(f"    * Ejecutando semilla {seed}...")
        for algo in algorithms:
            raw_records.append(ejecutar_algoritmo(algo, problem, seed, ejecutores))

    records = pd.DataFrame(raw_records, columns=["semilla", "algoritmo"] + METRICAS)
    _comprobar_greedy_determinista(records)
    output_dir.mkdir(parents=True, exist_ok=True)
    records.to_csv(output_dir / "resultados_estadisticos_semillas.csv", index=False)
    summary_report = _build_summary_report(algorithms, records)
    with open(output_dir / "resumen_estadistico.json", "w", encoding="utf-8") as f:
        json.dump(summary_report, f, ensure_ascii=False, indent=2)

    if plot:
        results = {a: {"hipervolumen": records[records["algoritmo"] == a]["hipervolumen"].tolist()}
                   for a in algorithms}
        _plot_boxplots(results, output_dir / "boxplot_hipervolumen.png")
    return summary_report


def _plot_boxplots(results: Dict[str, Dict[str, List[float]]], output_path: Path) -> None:
    plt.figure(figsize=(10, 5))
    algos = list(results.keys())
    data = [results[a]["hipervolumen"] for a in algos]

    bp = plt.boxplot(data, tick_labels=algos, patch_artist=True)
    colors = ["#2980b9", "#8e44ad", "#e67e22", "#27ae60", "#c0392b"]
    for patch, color in zip(bp["boxes"], colors):
        patch.set_facecolor(color)
        patch.set_alpha(0.7)

    plt.title("Distribución de Hipervolumen (15 Semillas Independientes)", fontsize=12, fontweight="bold")
    plt.ylabel("Hipervolumen (HV)", fontsize=11)
    plt.grid(True, linestyle=":", alpha=0.6)
    plt.tight_layout()
    plt.savefig(output_path, dpi=300)
    plt.close()


def run_scenario(scenario: str, seeds: List[int]) -> None:
    out_dir = scenario_output_dir(scenario)
    matrix, names = load_distance_matrix(scenario)
    problem = create_problem_instance(
        matrix, names, depot_name=ESCENARIOS[scenario], t_max=480.0, scenario=scenario
    )

    print(f"\n##### Escenario: {scenario} (depósito: {ESCENARIOS[scenario]}) #####")
    summary = run_statistical_benchmark(seeds, problem, out_dir)

    print("\n" + "=" * 80)
    print(f"  RESULTADOS DE LA BATERÍA ESTADÍSTICA ({len(seeds)} SEMILLAS) - {scenario}")
    print("=" * 80)
    print(f"{'Algoritmo':<18} | {'HV (Media ± Std)':<22} | {'Irreg. espaciado':<16} | {'p-valor vs NSGA-II':<18}")
    print("-" * 80)

    for algo, vals in summary["algoritmos"].items():
        hv_str = f"{vals['hipervolumen']['mean']:.1f} ± {vals['hipervolumen']['std']:.1f}"
        sp_str = f"{vals['irregularidad_espaciado']['mean']:.3f}"
        w = vals.get("test_wilcoxon_vs_nsga2")
        pval_str = f"{w['p_value']:.4e} *" if w and w["significant_at_005"] else ("N/A (Ref)" if algo == "NSGA-II" else f"{w['p_value']:.4e}")
        print(f"{algo:<18} | {hv_str:<22} | {sp_str:<16} | {pval_str:<18}")

    print("=" * 80)
    print("  * Diferencia estadísticamente significativa (p < 0.05)")
    print(f"  Ficheros guardados en '{out_dir.relative_to(BASE_DIR)}/'\n")


def main(argv: Optional[List[str]] = None) -> None:
    parser = argparse.ArgumentParser(description="Batería estadística multi-semilla")
    parser.add_argument("--escenario", choices=list(ESCENARIOS), default=None,
                        help="Escenario (hotel). Por defecto, todos.")
    args = parser.parse_args(argv)
    for scenario in ([args.escenario] if args.escenario else list(ESCENARIOS)):
        run_scenario(scenario, SEMILLAS)


if __name__ == "__main__":
    main()
