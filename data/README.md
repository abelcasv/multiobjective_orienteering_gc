# Datos del proyecto

Cada escenario (hotel base) tiene su carpeta con 31 nodos: el hotel (depósito, puntuación 0 y visita 0 min) y los 30 POIs.

| Carpeta | Depósito |
|---|---|
| `santa_catalina/` | Hotel Santa Catalina (Las Palmas) |
| `lopesan_villa_del_conde/` | Hotel Lopesan Villa del Conde |

Ficheros de cada carpeta:

- `matriz_tiempos.csv`: tiempos de conducción en minutos entre todos los nodos (31x31, asimétrica, sin `inf`/NaN).
- `puntos_interes.csv`: nombre, latitud, longitud, puntuación, tiempo de visita (min), `Categoria` y `Categoria_2`.
  La categoría principal es una de *Playa y costa*, *Montaña y naturaleza*, *Cultura e historia* o *Pueblos y ciudad* (el hotel lleva `Hotel`).
  `Categoria_2` es una segunda categoría opcional para los sitios mixtos (p. ej. Guayadeque: naturaleza y cultura). La asignación es criterio del equipo.
- `coordenadas.csv`: nombre, latitud, longitud (usado para exportar las rutas con coordenadas).

`auxiliar/` contiene la matriz completa de 32x32 con ambos hoteles y la matriz sin factor global de calibración (útil para el análisis de sensibilidad).

## Cómo se generaron

Con `scripts/build_time_matrix.ipynb` (ejecutable en Colab):

1. Red viaria de Gran Canaria (`network_type='drive'`) con OSMnx, quedándose con la mayor componente fuertemente conexa.
2. Cada POI y cada hotel se asocia al nodo de red más cercano.
3. Tiempos por camino mínimo (Dijkstra) con velocidades por tipo de vía y una penalización por sinuosidad de las carreteras.
4. Calibración con 12 pares medidos en Google Maps: se elige la penalización por curvas que menos error deja (K = 3000 grados/km, deducido de la matriz guardada con `scripts/build_road_paths.py`) y se aplica un factor global por mínimos cuadrados por el origen (×1,09; es la razón matriz final / matriz sin factor global de `auxiliar/`). El error medio frente a Google baja de 4,0 a 2,9 min (`output/figuras/calibracion_google.csv`).

## Origen y licencia

- Red viaria: © colaboradores de OpenStreetMap, licencia ODbL (https://www.openstreetmap.org/copyright).
- Tiempos de referencia para la calibración y la validación: 16 tiempos de trayecto en coche consultados manualmente en Google Maps (12 pares de calibración, consultados en día laborable a media mañana e incorporados al notebook en octubre de 2026, y 4 pares de validación con hotel, consultados el 24/10/2026). Se conservan en el repositorio (`scripts/build_time_matrix.ipynb`, `output/figuras/calibracion_google.csv` y `output/figuras/validacion_hoteles.csv`) únicamente para poder reproducir y verificar la calibración y la validación de la matriz. La matriz de tiempos deriva de OpenStreetMap (ODbL), no de Google: estos 16 valores solo fijan el factor global y miden su error. No se ha almacenado ningún otro contenido de Google Maps.
- Coordenadas de los hoteles: obtenidas de Google Maps.
- Puntuaciones (escala 0-10) y tiempos de visita (min) de los POIs: propuestos con un asistente de IA a partir del interés turístico general de cada lugar y revisados a mano por el equipo. Después se contrastaron con las valoraciones de Google Maps (consulta del 28/10/2026, 25 de los 30 POIs; Puerto de Mogán, Puerto de las Nieves, Tejeda y Playa del Inglés solo figuran como localidades sin valoración y la ficha de Charco de San Lorenzo no corresponde al lugar). La concordancia es moderada: correlación de Spearman 0,43 (p = 0,032) entre nuestra puntuación y la nota de Google, cuya media sube con la puntuación (4,52 con un 7, 4,53 con un 8, 4,70 con un 9 y 4,73 con un 10). Como las notas de Google se concentran entre 4,1 y 4,8 y apenas distinguen entre lugares, se mantuvieron las puntuaciones originales. No se guardan los datos de Google en el repositorio. Son valores ilustrativos, no proceden de una fuente medible (ver la sección de uso de IA de la memoria). Los hoteles tienen puntuación 0 y visita 0 por ser el depósito.

## Limitaciones

- Los tiempos son aproximados: no incluyen tráfico ni aparcamiento y pueden desviarse de Google Maps, sobre todo en rutas de montaña.
- Presa de las Niñas tiene tiempos muy altos hacia la cumbre (Tejeda 132 min, Roque Nublo 108 min) porque hay carreteras cortadas en la zona y el camino mínimo rodea por Mogán. Es un tiempo correcto con los cortes actuales: si se reabren, habría que regenerar la matriz. Este POI no aparece en ninguna ruta del frente de Pareto.
- El punto del Barranco de Fataga queda a 1,15 km del nodo de carretera más cercano y no se pudo acercar más: su tiempo de conducción llega solo hasta ese nodo y no incluye el acceso final.
- Las puntuaciones y los tiempos de visita son subjetivos: otro criterio cambiaría el frente de Pareto y las rutas recomendadas.
- Validación con 4 pares con hotel medidos en Google Maps después de construir la matriz (no se usaron para calibrar). La matriz es optimista en todos, con un error medio de 8,2 min frente a los 2,9 min de los pares de calibración (`output/figuras/validacion_hoteles.csv`):

  | Par | Matriz (min) | Google Maps (min) |
  |---|---|---|
  | Lopesan -> Dunas de Maspalomas | 2,3 | 4-10 (según el acceso) |
  | Lopesan -> Roque Nublo | 56,3 | 76 |
  | Santa Catalina -> Vegueta | 4,3 | 10 |
  | Vegueta -> Santa Catalina | 7,3 | 10 |

  Los mayores errores están en montaña (como Roque Nublo -> Puerto de Mogán en la calibración) y en tramos urbanos cortos, donde semáforos y tráfico pesan más que la velocidad de la vía. Las rutas que suben a la cumbre desde el sur y los trayectos urbanos son, por tanto, más largos en la realidad.
