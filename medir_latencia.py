"""
Mide la latencia de inferencia del sistema EN TU EQUIPO (observación 17): un ticket por vez (batch = 1),
con calentamiento, usando el mismo modelo que la aplicación (carpeta artefactos).
Uso (en la carpeta del proyecto, donde están app.py, p5_modelos.py, artefactos/, reales/ y tickets_reales.csv):
    python medir_latencia.py
No entrena nada y no cambia ningún resultado. Cierra la aplicación mientras lo ejecutas.
"""
import os, glob, time, platform
import numpy as np, pandas as pd, torch
from PIL import Image
from p5_modelos import SistemaMultimodal
t0 = time.perf_counter(); sis = SistemaMultimodal(os.environ.get("P5_ARTEFACTOS", "artefactos")); t_carga = time.perf_counter() - t0
real = pd.read_csv("tickets_reales.csv", encoding="utf-8").fillna("")
imgs = {os.path.basename(p): p for p in glob.glob("**/*.*", recursive=True) if p.lower().endswith((".jpg", ".jpeg", ".png", ".webp")) and not p.replace("\\", "/").startswith("dataset/")}
casos = []
for _, r in real.iterrows():
    n = str(r["imagen"]); im = Image.open(imgs[n]).convert("RGB") if n in imgs else None
    casos.append((str(r["texto"]), im))
print("Dispositivo:", "GPU " + torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU", "| PyTorch", torch.__version__, "|", platform.processor() or platform.machine())
for t, im in casos[:5]: sis.predecir(t, im)                         # calentamiento
tiempos = {"con foto": [], "sin foto": []}
for k in range(60):
    t, im = casos[k % len(casos)]
    a = time.perf_counter(); sis.predecir(t, im)
    if torch.cuda.is_available(): torch.cuda.synchronize()
    tiempos["con foto" if im is not None else "sin foto"].append(1000 * (time.perf_counter() - a))
filas = []
for k, v in tiempos.items():
    if v: filas.append({"Caso": k, "N": len(v), "media_ms": round(np.mean(v), 1), "p50_ms": round(np.percentile(v, 50), 1), "p95_ms": round(np.percentile(v, 95), 1), "max_ms": round(max(v), 1)})
r = pd.DataFrame(filas); print("\nTiempo de carga del modelo: %.1f s" % t_carga); print(r.to_string(index=False))
os.makedirs("resultados", exist_ok=True); r.to_csv("resultados/latencia_equipo.csv", index=False); print("\nGuardado: resultados/latencia_equipo.csv")
