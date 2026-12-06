"""
Reconstruye el MANIFIESTO de imágenes (observación 23 del docente): para cada imagen final de dataset/imagenes_ok
indica su archivo original, su origen (Wikimedia / sintética / otra) y, si es de Wikimedia, autor, licencia y URL.

Cómo funciona: dataset_tools.limpiar_imagenes() numeró las imágenes finales en orden (categoria_0001.jpg, ...) recorriendo
dataset/imagenes/<categoria>/ en orden alfabético y aplicando los mismos filtros. Este script repite ese recorrido SIN
modificar nada y anota qué archivo original recibió cada número. Después VERIFICA cada par comparando el hash visual.

Uso (desde la carpeta del proyecto, donde están dataset_tools.py y dataset/):   python manifiesto_imagenes.py
Salida: dataset/manifiesto_imagenes.csv y un resumen por origen y categoría. Requiere: pandas, pillow.
"""
import os, pandas as pd
from collections import Counter
from PIL import Image
import dataset_tools as dt

filas, descartes = [], Counter(); vistos = []
for cat in dt.CATS:
    k = 0
    for ruta in dt.listar_imagenes(os.path.join(dt.DIR_IMG, cat)):
        try:
            with Image.open(ruta) as im: im.load(); im = im.convert('RGB')
        except Exception:
            descartes['corrupta'] += 1; continue
        w, h = im.size
        if min(w, h) < dt.MIN_LADO or max(w, h) / max(1, min(w, h)) > 4:
            descartes['muy pequeña o aspecto raro'] += 1; continue
        hh = dt._ahash(im); nombre = os.path.basename(ruta); sintetica = nombre.startswith('gen_')
        if not sintetica and any(bin(hh ^ v).count('1') <= dt.UMBRAL_DUP for v in vistos):
            descartes['duplicada'] += 1; continue
        if not sintetica: vistos.append(hh)
        k += 1
        final = '%s_%04d.jpg' % (cat, k)
        origen = 'wikimedia' if nombre.startswith('wiki_') else ('sintetica_gen' if sintetica else 'otra/propia')
        filas.append({'imagen_final': '%s/%s' % (cat, final), 'categoria': cat, 'archivo_original': '%s/%s' % (cat, nombre), 'origen': origen, '_hash_orig': hh})
M = pd.DataFrame(filas)
# verificación: el hash visual de la imagen final debe parecerse al del original (tolerancia por el redimensionado y la compresión)
ok = []
for _, r in M.iterrows():
    p = os.path.join(dt.DIR_OK, r.imagen_final)
    if not os.path.exists(p): ok.append(False); continue
    with Image.open(p) as im: hf = dt._ahash(im.convert('RGB'))
    ok.append(bin(hf ^ r._hash_orig).count('1') <= 6)
M['verificada'] = ok; M = M.drop(columns='_hash_orig')
at = os.path.join('dataset', 'atribuciones.csv')
if os.path.exists(at):
    A = pd.read_csv(at, encoding='utf-8-sig').rename(columns={'archivo': 'archivo_original'}).drop_duplicates('archivo_original')   # el CSV de atribuciones repite archivos
    M = M.merge(A[['archivo_original', 'titulo', 'autor', 'licencia', 'url_pagina']], on='archivo_original', how='left')
M.to_csv(os.path.join('dataset', 'manifiesto_imagenes.csv'), index=False, encoding='utf-8-sig')
print('Imágenes en el manifiesto:', len(M), '| descartes reproducidos:', dict(descartes))
print('Verificadas (hash visual coincide con el original): %d de %d' % (M.verificada.sum(), len(M)))
print('\nPor origen:', M.origen.value_counts().to_dict()); print('\nPor categoría y origen:'); print(pd.crosstab(M.categoria, M.origen))
if 'licencia' in M: print('\nWikimedia con autor/licencia/URL:', int(M.loc[M.origen == 'wikimedia', 'licencia'].notna().sum()), 'de', int((M.origen == 'wikimedia').sum()))
print('\nGuardado: dataset/manifiesto_imagenes.csv')
print('Si "Verificadas" es menor que el total, el orden de los archivos originales cambió y NO se debe afirmar el origen de esas imágenes.')
