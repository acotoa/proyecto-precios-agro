"""Compara cada CSV de raw_data contra su boletín original (PDF o Excel) y lista diferencias."""
import glob, os, re, sys, collections
sys.path.insert(0, os.path.dirname(__file__))
from extraer_boletines_pdf import extraer, normalizar
import pandas as pd

def leer_csv(path):
    d = {}
    for l in open(path, encoding="utf-8"):
        p = l.rstrip("\r\n").split("\t")
        if len(p) == 3:
            d[p[0]] = (p[1], p[2].strip())
    return d

def leer_xls(path):
    d = {}
    hojas = {"principal": pd.read_excel(path, header=None, sheet_name=0)}  # la 1a hoja es la semana; "%" y "¢" son comparativos
    for df in hojas.values():
        for _, r in df.iterrows():
            vals = [v for v in r.tolist()]
            for i in range(0, len(vals) - 2):
                n, u, p = vals[i], vals[i + 1], vals[i + 2]
                if isinstance(n, str) and isinstance(u, str) and u.strip().upper() in {"KG","UND","ROLLO","CANAST","CANASTA","MT","MATA","KILO","UNIDAD","ROLLITO"}:
                    pr = "" if (isinstance(p, str) and p.strip().startswith("-")) or pd.isna(p) else str(p)
                    d[normalizar(n.strip())] = (u.strip().upper(), pr)
    return d

def clave(nombre_archivo):
    return re.sub(r"^PNS_Ferias_", "", os.path.splitext(os.path.basename(nombre_archivo))[0])

def main(BASE, salida):
    csvs = {clave(f): f for f in glob.glob(f"{BASE}/raw_data/*/*/*.csv")}
    orig = {clave(f): f for f in glob.glob(f"{BASE}/extracted_data/*/*/*.*")}
    res = collections.Counter(); detalle = []
    for k, fo in sorted(orig.items(), key=lambda x: x[1]):
        if k not in csvs:
            res["sin_csv"] += 1; detalle.append((k, "SIN CSV", "")); continue
        c = leer_csv(csvs[k])
        try:
            o = leer_xls(fo) if fo.endswith(".xls") else {a: (b, p) for a, b, p in extraer(fo)}
        except Exception as e:
            res["error_lectura"] += 1; detalle.append((k, "ERROR", str(e)[:60])); continue
        if len(o) < 30:
            res["original_ilegible"] += 1; detalle.append((k, "ORIGINAL ILEGIBLE", len(o))); continue
        faltan = sorted(set(o) - set(c)); sobran = sorted(set(c) - set(o))
        precio = []
        for p in set(o) & set(c):
            try:
                if o[p][1] != c[p][1] and not (o[p][1] and c[p][1] and abs(float(o[p][1].replace(",", ".")) - float(c[p][1].replace(",", "."))) < 0.01):
                    precio.append((p, c[p][1], o[p][1]))
            except ValueError:
                precio.append((p, c[p][1], o[p][1]))
        if faltan: res["con_faltantes"] += 1; detalle.append((k, "FALTA EN CSV", faltan))
        if sobran: res["con_sobrantes"] += 1; detalle.append((k, "SOBRA EN CSV", sobran))
        if precio: res["con_precio_distinto"] += 1; detalle.append((k, "PRECIO DISTINTO (csv, original)", precio))
        if not (faltan or sobran or precio): res["iguales"] += 1
    print(dict(res))
    pd.DataFrame(detalle, columns=["boletin", "tipo", "detalle"]).to_csv(salida, index=False)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
