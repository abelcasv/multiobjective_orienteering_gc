import json
import unittest

from src.core.problem import GAConfig
from src.pipeline import scenario_output_dir
from src.planificador import cargar_categorias, categorias_disponibles, optimizar_ruta

RAPIDO = GAConfig(population_size=40, generations=40)
SC = "santa_catalina"
LOPESAN = "lopesan_villa_del_conde"
TODAS = categorias_disponibles(SC)


def _todas_las_rutas(resultado):
    """Frente completo más las 3 rutas recomendadas."""
    rutas = list(resultado.frente) + [resultado.express, resultado.equilibrada, resultado.exhaustiva]
    return [ind for ind in rutas if ind is not None]


class TestOptimizarRuta(unittest.TestCase):
    def test_excluidos_no_aparecen_en_ninguna_ruta(self) -> None:
        excluidos = ["Bufadero de la Garita", "Tufia (Poblado y Playa)", "Arucas (Iglesia)"]
        res = optimizar_ruta(SC, 480, TODAS, excluidos, config=RAPIDO)
        self.assertFalse(res.vacio)
        for ind in _todas_las_rutas(res):
            for nombre in excluidos:
                self.assertNotIn(nombre, res.paradas(ind))

    def test_obligatorio_aparece_en_todas_las_rutas(self) -> None:
        for escenario, obligatorio in ((SC, "Playa de las Canteras"), (LOPESAN, "Roque Nublo")):
            with self.subTest(escenario=escenario):
                res = optimizar_ruta(escenario, 480, TODAS, [], obligatorio=obligatorio, config=RAPIDO)
                self.assertFalse(res.vacio)
                for ind in _todas_las_rutas(res):
                    self.assertIn(obligatorio, res.paradas(ind))

    def test_ninguna_ruta_supera_t_max(self) -> None:
        for t_max in (180, 300, 480):
            with self.subTest(t_max=t_max):
                res = optimizar_ruta(LOPESAN, t_max, TODAS, ["Barranco de Fataga"],
                                     obligatorio="Dunas de Maspalomas", config=RAPIDO)
                self.assertFalse(res.vacio)
                for ind in _todas_las_rutas(res):
                    self.assertLessEqual(ind.total_time, t_max)
                    self.assertEqual(ind.violation, 0.0)

    def test_solo_aparecen_pois_de_las_categorias_marcadas(self) -> None:
        cats = cargar_categorias(SC)
        res = optimizar_ruta(SC, 480, ["Playa y costa"], [], config=RAPIDO)
        self.assertFalse(res.vacio)
        for ind in _todas_las_rutas(res):
            for nombre in res.paradas(ind):
                self.assertIn("Playa y costa", cats[nombre])

    def test_obligatorio_se_admite_aunque_su_categoria_no_este_marcada(self) -> None:
        res = optimizar_ruta(SC, 480, ["Playa y costa"], [], obligatorio="Roque Nublo", config=RAPIDO)
        self.assertFalse(res.vacio)
        for ind in _todas_las_rutas(res):
            self.assertIn("Roque Nublo", res.paradas(ind))

    def test_categorias_vacias_da_resultado_vacio_con_motivo(self) -> None:
        res = optimizar_ruta(SC, 480, [], [], config=RAPIDO)
        self.assertTrue(res.vacio)
        self.assertIsNone(res.express)
        self.assertIn("categoría", res.motivo)

    def test_obligatorio_descartado_da_resultado_vacio_con_motivo(self) -> None:
        res = optimizar_ruta(SC, 480, TODAS, ["Roque Nublo"], obligatorio="Roque Nublo", config=RAPIDO)
        self.assertTrue(res.vacio)
        self.assertIn("has descartado la visita obligatoria", res.motivo.lower())

    def test_obligatorio_que_no_cabe_da_resultado_vacio_con_motivo(self) -> None:
        # Desde Santa Catalina, ir al Roque Nublo, visitarlo y volver lleva unos 230 min.
        res = optimizar_ruta(SC, 200, TODAS, [], obligatorio="Roque Nublo", config=RAPIDO)
        self.assertTrue(res.vacio)
        self.assertIn("no cabe", res.motivo)
        self.assertEqual(res.a_dict()["opciones_recomendadas"], {})

    def test_sin_lugares_permitidos_da_resultado_vacio_con_motivo(self) -> None:
        playas = [n for n, c in cargar_categorias(SC).items() if "Playa y costa" in c]
        res = optimizar_ruta(SC, 480, ["Playa y costa"], playas, config=RAPIDO)
        self.assertTrue(res.vacio)
        self.assertIn("ningún lugar", res.motivo)

    def test_nombres_desconocidos_lanzan_value_error(self) -> None:
        with self.assertRaises(ValueError):
            optimizar_ruta("hotel_inventado", 480, TODAS, [])
        with self.assertRaises(ValueError):
            optimizar_ruta(SC, 480, ["Gastronomía"], [])
        with self.assertRaises(ValueError):
            optimizar_ruta(SC, 480, TODAS, ["Teide"])
        with self.assertRaises(ValueError):
            optimizar_ruta(SC, 480, TODAS, [], obligatorio="Hotel Santa Catalina (Las Palmas)")

    # ---- F-04: visita obligatoria con categorías vacías y restricciones combinadas ----
    def test_categorias_vacias_con_obligatorio_factible(self) -> None:
        res = optimizar_ruta(SC, 480, [], [], obligatorio="Roque Nublo", config=RAPIDO)
        self.assertFalse(res.vacio)
        self.assertIsNone(res.motivo)
        # Solo está permitido el obligatorio: la única ruta es ir a él y volver.
        self.assertEqual(len(res.problema.available_nodes()), 1)
        self.assertEqual([res.paradas(ind) for ind in res.frente], [["Roque Nublo"]])
        datos = res.a_dict()
        for clave in ("express", "equilibrada", "exhaustiva"):
            ruta = datos["opciones_recomendadas"][clave]
            self.assertEqual(ruta["paradas_ordenadas"], ["Roque Nublo"])
            self.assertLessEqual(ruta["tiempo_total_min"], 480)
            self.assertEqual(ruta["itinerario_completo"][0], ruta["itinerario_completo"][-1])

    def test_categorias_vacias_con_obligatorio_que_no_cabe(self) -> None:
        res = optimizar_ruta(SC, 200, [], [], obligatorio="Roque Nublo", config=RAPIDO)
        self.assertTrue(res.vacio)
        self.assertIn("no cabe", res.motivo)

    def test_obligatorio_de_categoria_no_marcada_no_esta_prohibido(self) -> None:
        res = optimizar_ruta(SC, 480, ["Playa y costa"], [], obligatorio="Roque Nublo", config=RAPIDO)
        nodo = res.nombres.index("Roque Nublo")
        self.assertEqual(res.problema.mandatory_node, nodo)
        self.assertNotIn(nodo, res.problema.forbidden_nodes)

    def test_obligatorio_descartado_tiene_prioridad_con_categorias_vacias(self) -> None:
        res = optimizar_ruta(SC, 480, [], ["Roque Nublo"], obligatorio="Roque Nublo", config=RAPIDO)
        self.assertTrue(res.vacio)
        self.assertIn("has descartado la visita obligatoria", res.motivo.lower())

    def test_restricciones_duplicadas(self) -> None:
        # Descartes repetidos y un obligatorio cuya categoría no está marcada: forbidden_nodes
        # no repite nodos y nunca contiene el obligatorio.
        excluidos = ["Tufia (Poblado y Playa)", "Tufia (Poblado y Playa)", "Bufadero de la Garita"]
        res = optimizar_ruta(SC, 480, ["Playa y costa"], excluidos, obligatorio="Roque Nublo", config=RAPIDO)
        self.assertFalse(res.vacio)
        prohibidos = res.problema.forbidden_nodes
        self.assertEqual(len(prohibidos), len(set(prohibidos)))
        self.assertNotIn(res.problema.mandatory_node, prohibidos)
        for ind in _todas_las_rutas(res):
            self.assertIn("Roque Nublo", res.paradas(ind))
            self.assertNotIn("Tufia (Poblado y Playa)", res.paradas(ind))
        # El obligatorio repetido entre los descartados sigue siendo una contradicción.
        res = optimizar_ruta(SC, 480, TODAS, ["Roque Nublo", "Roque Nublo"], obligatorio="Roque Nublo", config=RAPIDO)
        self.assertTrue(res.vacio)

    def test_restricciones_incompatibles_no_lanzan_excepciones(self) -> None:
        todos = list(cargar_categorias(SC))
        casos = [
            dict(t_max=480, categorias=TODAS, excluidos=todos, obligatorio=None),          # todo descartado
            dict(t_max=480, categorias=[], excluidos=[], obligatorio=None),                # nada marcado
            dict(t_max=30, categorias=TODAS, excluidos=[], obligatorio=None),              # nada cabe
            dict(t_max=480, categorias=TODAS, excluidos=["Roque Nublo"], obligatorio="Roque Nublo"),
            dict(t_max=100, categorias=TODAS, excluidos=[], obligatorio="Roque Nublo"),
        ]
        for caso in casos:
            with self.subTest(**{k: v for k, v in caso.items() if k != "excluidos"}):
                res = optimizar_ruta(SC, caso["t_max"], caso["categorias"], caso["excluidos"],
                                     obligatorio=caso["obligatorio"], config=RAPIDO)
                self.assertTrue(res.vacio)
                self.assertTrue(res.motivo)
                self.assertEqual(res.a_dict()["opciones_recomendadas"], {})

    def test_sin_restricciones_reproduce_main(self) -> None:
        """Con todas las categorías y nada descartado sale el mismo frente que main.py."""
        res = optimizar_ruta(SC, 480, TODAS, [])
        with open(scenario_output_dir(SC) / "rutas_pareto.json", encoding="utf-8") as f:
            esperado = json.load(f)
        obtenido = res.a_dict()
        self.assertEqual(obtenido["frente_pareto_completo"], esperado["frente_pareto_completo"])
        for clave in ("express", "equilibrada", "exhaustiva"):
            self.assertEqual(obtenido["opciones_recomendadas"][clave],
                             esperado["opciones_recomendadas"][clave])


if __name__ == "__main__":
    unittest.main()
