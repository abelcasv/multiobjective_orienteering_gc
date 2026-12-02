"""F-06: el notebook de construcción exporta los datos con la estructura que usa el proyecto.

Comprueba que los POIs escritos en scripts/build_time_matrix.ipynb (incluidas las categorías)
coinciden con data/<escenario>/puntos_interes.csv, y que la celda de exportación escribe las
7 columnas que necesitan src/planificador.py y dashboard.py.
"""
import io
import json
import re
import unittest
from pathlib import Path

import pandas as pd

from src.pipeline import ESCENARIOS
from src.planificador import cargar_categorias, categorias_disponibles

BASE = Path(__file__).resolve().parent.parent
NOTEBOOK = BASE / "scripts" / "build_time_matrix.ipynb"
COLUMNAS = ["Nombre", "Latitud", "Longitud", "Puntuacion", "Tiempo_Visita_Min", "Categoria", "Categoria_2"]
CATEGORIAS = {"Cultura e historia", "Montaña y naturaleza", "Playa y costa", "Pueblos y ciudad"}


def _celdas() -> list:
    with open(NOTEBOOK, encoding="utf-8") as f:
        return ["".join(c["source"]) for c in json.load(f)["cells"]]


def _pois_del_notebook() -> pd.DataFrame:
    celda = next(c for c in _celdas() if 'csv_data = """' in c)
    return pd.read_csv(io.StringIO(re.search(r'csv_data = """(.*?)"""', celda, re.S).group(1)))


class TestDatosNotebook(unittest.TestCase):
    def test_pois_del_notebook_coinciden_con_los_csv_versionados(self) -> None:
        nb = _pois_del_notebook()
        self.assertEqual(list(nb.columns), COLUMNAS)
        for escenario in ESCENARIOS:
            with self.subTest(escenario=escenario):
                csv = pd.read_csv(BASE / "data" / escenario / "puntos_interes.csv")
                self.assertEqual(list(csv.columns), COLUMNAS)
                pois = csv[csv["Categoria"] != "Hotel"].reset_index(drop=True)
                pd.testing.assert_frame_equal(nb, pois, check_dtype=False)

    def test_categorias_validas_y_hotel_marcado(self) -> None:
        nb = _pois_del_notebook()
        self.assertTrue(nb["Categoria"].isin(CATEGORIAS).all())
        self.assertTrue(nb["Categoria_2"].dropna().isin(CATEGORIAS).all())
        for escenario, hotel in ESCENARIOS.items():
            csv = pd.read_csv(BASE / "data" / escenario / "puntos_interes.csv")
            fila = csv[csv["Nombre"] == hotel]
            self.assertEqual(fila["Categoria"].tolist(), ["Hotel"])

    def test_la_exportacion_escribe_las_siete_columnas(self) -> None:
        celda = next(c for c in _celdas() if "puntos_interes.csv" in c and "COLS =" in c)
        cols = re.search(r"COLS = (\[.*?\])", celda).group(1)
        self.assertEqual(eval(cols), COLUMNAS)  # noqa: S307 (lista literal del notebook)
        hoteles = next(c for c in _celdas() if "df_h = pd.DataFrame(HOTELES" in c)
        self.assertIn('df_h["Categoria"] = "Hotel"', hoteles)
        self.assertIn('df_h["Categoria_2"]', hoteles)

    def test_el_planificador_lee_las_categorias(self) -> None:
        for escenario in ESCENARIOS:
            self.assertEqual(len(cargar_categorias(escenario)), 30)
            self.assertEqual(set(categorias_disponibles(escenario)), CATEGORIAS)


if __name__ == "__main__":
    unittest.main()
