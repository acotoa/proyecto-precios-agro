"""Reconstruye los CSV de boletines a partir de los originales del CNP.

Reglas (ver docs/calidad_extraccion.md):
  * Excel (2012 - jul 2015): el Excel es la fuente; conserva decimales (27.5) que los CSV truncaban.
  * PDF con texto: se parte del CSV existente y se AGREGAN los productos que el CSV omitió
    (p. ej. PIÑAGRANDE 2017-2018, PAPAAMARILLA/PAPABLANCA 2019-2021, AGUACATECRIOLLO 2020-2021),
    solo si su nombre es conocido y tiene precio.
  * PDF imagen (ago 2015 - ene 2017, 26-09-2020): se conserva el CSV existente.
  * Boletines sin CSV ni texto: transcripción manual en data/manual/.
Uso: python scripts/reconstruir_raw.py "<carpeta Ferias - Datos de precios>" data/raw_cnp
"""
import collections, glob, os, re, sys
sys.path.insert(0, os.path.dirname(__file__))
from extraer_boletines_pdf import extraer
from validar_raw_vs_originales import leer_csv, leer_xls, clave

BASE, SALIDA = sys.argv[1], sys.argv[2]
MANUAL = os.path.join(os.path.dirname(__file__), "..", "data", "manual")

def fmt(p):
    if p in ("", None): return ""
    v = float(str(p).replace(",", "."))
    return str(int(v)) if v == int(v) else str(v)

def nombre_salida(k):
    n, f = k.split("_"); d, m, a = f.split("-")
    return f"{int(n):02d}_{d}-{m}-{a[-2:]}", "20" + a[-2:]

csvs = {clave(f): f for f in glob.glob(f"{BASE}/raw_data/*/*/*.csv")}
orig = {clave(f): f for f in glob.glob(f"{BASE}/extracted_data/*/*/*.*")}
manual = {clave(f): f for f in glob.glob(f"{MANUAL}/*.csv")}
conocidos = collections.Counter(p for f in csvs.values() for p in leer_csv(f))
conocidos.update(["PIÑAGRANDE", "PAPAAMARILLA", "PAPABLANCA", "AGUACATECRIOLLO", "MELON", "MANGAPEQUEÑA"])

log = []
for k in sorted(set(orig) | set(csvs) | set(manual)):
    fo, fc = orig.get(k), csvs.get(k)
    if k in manual:
        filas, fuente = leer_csv(manual[k]), "manual"
    elif fo and fo.endswith(".xls"):
        filas, fuente = leer_xls(fo), "excel"
    else:
        filas = dict(leer_csv(fc)) if fc else {}
        fuente = "csv"
        if fo:
            o = {a: (b, p) for a, b, p in extraer(fo)}
            agregados = [p for p in o if p not in filas and o[p][1] and (conocidos[p] >= 5 or p in ("PIÑAGRANDE","PAPAAMARILLA","PAPABLANCA","AGUACATECRIOLLO","MELON"))]
            for p in agregados:
                filas[p] = o[p]
            if agregados:
                fuente = "csv+pdf"; log.append((k, "agregados_desde_pdf", ";".join(sorted(agregados))))
            if not o:
                fuente = "csv (pdf imagen)"
    nombre, anio = nombre_salida(k)
    os.makedirs(f"{SALIDA}/{anio}", exist_ok=True)
    with open(f"{SALIDA}/{anio}/{nombre}.csv", "w", encoding="utf-8", newline="\n") as f:
        for prod in sorted(filas):
            u, p = filas[prod]
            f.write(f"{prod}\t{u}\t{fmt(p)}\n")
    log.append((k, "fuente", fuente))
import pandas as pd
df = pd.DataFrame(log, columns=["boletin", "tipo", "detalle"])
df.to_csv(os.path.join(SALIDA, "..", "reconstruccion_log.csv"), index=False)
print(df[df.tipo == "fuente"].detalle.value_counts().to_dict())
print("boletines con productos agregados:", (df.tipo == "agregados_desde_pdf").sum())
