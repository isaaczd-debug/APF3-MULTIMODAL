"""
Prueba los tickets de tickets_reales.csv con el modelo YA entrenado (carpeta artefactos/).
NO entrena nada y NO cambia ningun resultado del informe.

Uso (desde la carpeta del proyecto, donde estan app.py, p5_modelos.py y artefactos/):
    python probar_reales.py

Necesita:
    tickets_reales.csv   (en la carpeta del proyecto)
    reales/              (carpeta con las imagenes real01.jpg, real02.jpg, ...)
"""
import os
import glob
import pandas as pd
from PIL import Image
from p5_modelos import SistemaMultimodal

CARPETA_ARTEFACTOS = os.environ.get("P5_ARTEFACTOS", "artefactos")
CSV = "tickets_reales.csv"

if not os.path.exists(CSV):
    raise SystemExit("Falta %s en esta carpeta." % CSV)

real = pd.read_csv(CSV, encoding="utf-8").fillna("")
imagenes = {os.path.basename(p): p for p in glob.glob("**/*.*", recursive=True)
            if p.lower().endswith((".jpg", ".jpeg", ".png", ".webp")) and "dataset" not in p.replace("\\", "/").split("/")[0]}

print("Cargando modelo desde '%s' ..." % CARPETA_ARTEFACTOS)
sis = SistemaMultimodal(CARPETA_ARTEFACTOS)

filas = []
for _, rw in real.iterrows():
    nombre = str(rw["imagen"])
    if nombre and nombre not in imagenes:
        print("AVISO: no encuentro la imagen '%s'; se prueba solo con el texto." % nombre)
    im = Image.open(imagenes[nombre]).convert("RGB") if nombre in imagenes else None
    r = sis.predecir(str(rw["texto"]), im)
    esperado = rw["categoria"]
    if esperado == "CONFLICTO":
        ok = "Revision" in r["ruta"]
    else:
        ok = r["tipo"] == esperado
    filas.append({"texto": rw["texto"], "tipo_caso": rw.get("tipo_caso", ""), "esperado": esperado,
                  "predicho": r["tipo"], "ok": bool(ok), "con_foto": im is not None, "ruta": r["ruta"]})

rr = pd.DataFrame(filas)
pd.set_option("display.width", 250, "display.max_colwidth", 55)
print()
print(rr[["texto", "tipo_caso", "esperado", "predicho", "ok", "ruta"]].to_string())
print()
print("Aciertos: %d de %d  (exactitud %.1f %%)" % (rr.ok.sum(), len(rr), 100 * rr.ok.mean()))
print("Por tipo de entrada (con_foto):")
print(rr.groupby("con_foto").ok.agg(["sum", "count", "mean"]))
print("Casos enviados a revision humana: %.1f %%" % (100 * rr["ruta"].str.contains("Revision").mean()))

os.makedirs("resultados", exist_ok=True)
rr.to_csv("resultados/tickets_reales_resultados.csv", index=False, encoding="utf-8-sig")
print("\nGuardado: resultados/tickets_reales_resultados.csv")
