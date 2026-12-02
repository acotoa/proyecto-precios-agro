"""Extrae a CSV (formato raw_data) los boletines del CNP que solo existen en PDF.

Uso:  python scripts/extraer_boletines_pdf.py <pdf> <csv_salida>
Formato de salida: PRODUCTO<TAB>UNIDAD<TAB>PRECIO, sin encabezado, igual que raw_data.
"""
import re
import subprocess
import sys
import unicodedata

UNIDADES = r"((?i:Kilo|Unidad|Mata|Rollito|Rollo|Canasta|Kg|Und))"
PATRON = re.compile(rf"([A-Za-zÁÉÍÓÚÜÑáéíóúüñ][A-Za-zÁÉÍÓÚÜÑáéíóúüñ ]+?)\s+{UNIDADES}(?:\s+(\d+(?:[.,]\d+)?|-+))?(?=\s{{2,}}|\s*$|\s+[A-ZÁÉÍÓÚÑ])")


def normalizar(nombre: str) -> str:
    """'Brócoli' -> 'BROCOLI', 'Ñampi' -> 'ÑAMPI' (igual que los CSV existentes)."""
    salida = []
    for ch in nombre.upper().replace(" ", ""):
        if ch == "Ñ":
            salida.append(ch)
        else:
            salida.append(unicodedata.normalize("NFD", ch)[0])
    return "".join(salida)


def extraer(pdf: str):
    texto = subprocess.run(["pdftotext", "-layout", pdf, "-"], capture_output=True, text=True, check=True).stdout
    filas = []
    for linea in texto.splitlines():
        for nombre, unidad, precio in PATRON.findall(linea):
            nombre = nombre.strip()
            if nombre.upper().startswith(("PRODUCTO", "PRECIO", "UNIDAD")):
                continue
            filas.append((normalizar(nombre), unidad.upper(), "" if (not precio or precio.startswith("-")) else precio))
    return filas


if __name__ == "__main__":
    pdf, salida = sys.argv[1], sys.argv[2]
    filas = extraer(pdf)
    if len(filas) < 40:
        sys.exit(f"Solo se extrajeron {len(filas)} productos de {pdf}; revisar a mano (puede ser una imagen).")
    with open(salida, "w", encoding="utf-8", newline="\n") as f:
        for fila in sorted(filas):
            f.write("\t".join(fila) + "\n")
    print(f"{salida}: {len(filas)} productos")
