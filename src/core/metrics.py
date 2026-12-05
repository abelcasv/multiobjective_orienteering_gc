from typing import List, Tuple, Dict, Any
import numpy as np
from scipy import stats


def calcular_hipervolumen(
    points: List[Tuple[float, float]],
    ref_point: Tuple[float, float] = (480.0, 0.0),
) -> float:
    t_ref, s_ref = ref_point
    valid = [p for p in points if p[0] <= t_ref and p[1] >= s_ref]
    if not valid:
        return 0.0

    valid.sort(key=lambda p: p[0])
    non_dominated: List[Tuple[float, float]] = []
    max_score = s_ref

    for t, s in valid:
        if s > max_score:
            non_dominated.append((t, s))
            max_score = s

    hypervolume = 0.0
    for i, (t_curr, s_curr) in enumerate(non_dominated):
        t_next = non_dominated[i + 1][0] if i + 1 < len(non_dominated) else t_ref
        hypervolume += (t_next - t_curr) * (s_curr - s_ref)

    return float(hypervolume)


def calcular_irregularidad_espaciado(points: List[Tuple[float, float]]) -> float:
    """Irregularidad del espaciado entre soluciones consecutivas de un frente (métrica propia).

    Con los puntos ordenados por tiempo y d_i la distancia euclídea entre los puntos i e i+1
    (i = 1..N-1), devuelve

        I = sum_i |d_i - mean(d)| / ((N - 1) * mean(d)),

    es decir, la desviación absoluta media de los huecos relativa a su media. Vale 0 si todos
    los huecos son iguales y crece cuanto más irregular es el espaciado.

    NO es el Spread Delta de Deb et al. (2002): no incluye los términos d_f y d_l de distancia
    a los extremos del frente óptimo, que en este problema no se conocen. Limitaciones:
    - no mide la extensión del frente, solo la regularidad de sus huecos;
    - se calcula en las unidades originales (minutos y puntos) sin normalizar, así que los
      huecos están dominados por el eje del tiempo;
    - con menos de 2 puntos, o si todos coinciden, devuelve 0.
    """
    if len(points) < 2:
        return 0.0

    sorted_pts = sorted(points, key=lambda p: p[0])
    distances = [
        np.hypot(sorted_pts[i + 1][0] - sorted_pts[i][0], sorted_pts[i + 1][1] - sorted_pts[i][1])
        for i in range(len(sorted_pts) - 1)
    ]
    mean_dist = np.mean(distances)
    if mean_dist == 0:
        return 0.0

    numerator = sum(abs(d - mean_dist) for d in distances)
    denominator = len(distances) * mean_dist
    return float(numerator / denominator) if denominator > 0 else 0.0


def _validar_muestras_pareadas(sample_a: List[float], sample_b: List[float]) -> Tuple[np.ndarray, np.ndarray]:
    a = np.asarray(sample_a, dtype=float)
    b = np.asarray(sample_b, dtype=float)
    if a.ndim != 1 or b.ndim != 1:
        raise ValueError("Las muestras deben ser vectores unidimensionales.")
    if a.size != b.size:
        raise ValueError(f"El test de Wilcoxon es pareado: las muestras deben tener el mismo tamaño "
                         f"({a.size} frente a {b.size}).")
    if a.size == 0:
        raise ValueError("Las muestras están vacías.")
    if not (np.all(np.isfinite(a)) and np.all(np.isfinite(b))):
        raise ValueError("Las muestras contienen valores no finitos (NaN o infinito).")
    return a, b


def test_wilcoxon(sample_a: List[float], sample_b: List[float]) -> Dict[str, Any]:
    """Test pareado de rangos con signo de Wilcoxon, bilateral (scipy.stats.wilcoxon).

    Las posiciones i de las dos muestras deben corresponder al mismo par (la misma semilla).
    Los datos inválidos (tamaños distintos, vacíos o no finitos) lanzan ValueError: nunca se
    sustituye por otro test. Las diferencias nulas se descartan (zero_method="wilcox", el valor
    por defecto de scipy). scipy usa la distribución exacta si no hay empates ni diferencias
    nulas y n <= 50; en otro caso usa la aproximación normal sin corrección de continuidad
    (correction=False, valor por defecto), o una permutación exacta si n <= 13. El método usado
    se devuelve en "metodo".
    Si todas las diferencias son nulas no hay nada que contrastar: se devuelve p = 1 con
    metodo = "sin_diferencias".
    """
    a, b = _validar_muestras_pareadas(sample_a, sample_b)
    diffs = a - b
    nonzero = np.abs(diffs[diffs != 0])
    info = {
        "n_pares": int(diffs.size),
        "n_diferencias_nulas": int(diffs.size - nonzero.size),
        "empates_en_rangos": bool(nonzero.size != np.unique(nonzero).size),
    }
    if nonzero.size == 0:
        return {"statistic": 0.0, "p_value": 1.0, "significant_at_005": False,
                "metodo": "sin_diferencias", **info}
    res = stats.wilcoxon(a, b, alternative="two-sided", correction=False)
    if diffs.size > 50 or info["n_diferencias_nulas"] > 0 or info["empates_en_rangos"]:
        metodo = "permutacion_exacta" if diffs.size <= 13 else "aproximacion_normal"
    else:
        metodo = "exacto"
    return {
        "statistic": float(res.statistic),
        "p_value": float(res.pvalue),
        "significant_at_005": bool(res.pvalue < 0.05),
        "metodo": metodo,
        **info,
    }


def resumen_estadistico(sample: List[float]) -> Dict[str, float]:
    arr = np.array(sample, dtype=float)
    return {
        "mean": float(np.mean(arr)),
        "std": float(np.std(arr)),
        "median": float(np.median(arr)),
        "min": float(np.min(arr)),
        "max": float(np.max(arr)),
    }
