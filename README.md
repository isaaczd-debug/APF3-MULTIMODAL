# Sistema Inteligente Multimodal para Mesa de Ayuda de TI

Sistema de inteligencia artificial multimodal diseñado para **clasificar, priorizar y derivar automáticamente incidentes de soporte de TI** combinando la descripción textual del usuario (en español o inglés) con la fotografía o captura de pantalla adjunta.

Desarrollado como Proyecto Final del curso de **Inteligencia Artificial** — Facultad de Ingeniería de Sistemas y Software, **Universidad Tecnológica del Perú (UTP)** (2026).

---

## Tabla de Contenidos
- [Descripción del Problema y Solución](#descripción-del-problema-y-solución)
- [Arquitectura del Modelo](#arquitectura-del-modelo)
- [Dataset: DS-MesaTI](#dataset-ds-mesati)
- [Resultados Experimentales](#resultados-experimentales)
- [Estructura del Repositorio](#estructura-del-repositorio)
- [Instalación y Ejecución](#instalación-y-ejecución)
- [Cuentas de Demostración y Roles](#cuentas-de-demostración-y-roles)
- [Autores](#autores)

---

## Descripción del Problema y Solución

En las mesas de ayuda corporativas, el triaje manual de tickets es lento, subjetivo y propenso a errores de enrutamiento, especialmente cuando los usuarios redactan reportes ambiguos (p. ej., *"no funciona"* o *"necesito ayuda"*) y la información clave reside en la imagen adjunta.

Este sistema automatiza el flujo completo de atención:
1. **Clasificación en 11 categorías** de incidentes de TI (hardware, software, redes, servidores, climatización, energía/UPS, etc.).
2. **Priorización (Alta, Media, Baja)** basada en matriz ITIL (Impacto × Urgencia) con plazos de atención (SLA: 4 h, 24 h y 72 h).
3. **Derivación inteligente** al técnico del área responsable con menor carga de tickets abiertos.
4. **Verificador de consistencia y control humano:** Si la confianza global es menor a `τ_auto = 0.68`, o si el texto y la imagen se contradicen con alta confianza, el ticket se deriva automáticamente a **revisión humana**.

---

## Arquitectura del Modelo

El sistema emplea una arquitectura híbrida de Deep Learning con fusión intermedia:

- **Rama de Texto:** `distilbert-base-multilingual-cased` ajustado (fine-tuning) con longitud máxima de 64 tokens (`64 × 768`).
- **Rama de Imagen:** `ResNet-50` preentrenada en ImageNet con fine-tuning en el último bloque (`layer4`), extrayendo una cuadrícula espacial de `7 × 7` zonas (`49 × 2048`).
- **Proyección y Tokens Nulos:** Proyección lineal a un espacio común de `d = 256` dimensiones, incorporando un *token nulo* aprendido por modalidad para operar ante la ausencia de fotografía o texto.
- **Fusión Multimodal (Atención Cruzada Bidireccional):** 4 cabezas de atención (`texto → imagen` e `imagen → texto`) combinadas mediante una compuerta (*gate*) aprendida que pondera el peso de cada modalidad y genera mapas de atención interpretables.
- **Estimación de Prioridad:** Modelo de Regresión Logística sobre características TF-IDF del texto y las probabilidades de categoría predichas.

---

## Dataset: DS-MesaTI

Ante la ausencia de datasets públicos de soporte de TI con texto, fotografía y etiquetas, se construyó el corpus propio **DS-MesaTI**:
- **2,344 tickets** en total (75.3 % español, 24.7 % inglés): 915 de texto claro, 915 de texto ambiguo, 440 solo texto y 74 de conflicto texto–imagen.
- **915 imágenes únicas** distribuidas en 11 categorías (provenientes de Wikimedia Commons, capturas generadas por código, difusión con SD-Turbo y búsquedas web con fines estrictamente académicos).
- **Partición sin fuga de información:** `70 %` entrenamiento (1,590) / `15 %` validación (377) / `15 %` prueba (377), estratificada por categoría y agrupada por imagen (`0` imágenes y `0` textos compartidos entre particiones).

---

## Resultados Experimentales

Evaluación sobre el conjunto de prueba (340 tickets sin conflicto):

| Modelo / Estrategia | Modalidad | Accuracy | F1-Macro | Acc. Texto Ambiguo |
| :--- | :--- | :---: | :---: | :---: |
| **Baseline (SVM Lineal + TF-IDF)** | Solo texto | 0.650 | 0.657 | 14.6 % |
| **DistilBERT Multilingüe** | Solo texto | 0.662 | 0.672 | 16.8 % |
| **ResNet-50 (Fine-tuning)** | Solo imagen | 0.847 | 0.839 | 84.7 % |
| **Fusión Tardía (Promedio)** | Texto + Imagen | 0.901 | 0.900 | 80.3 % |
| **Concatenación (Fusión Temprana)** | Texto + Imagen | 0.918 | 0.918 | 81.0 % |
| **Atención Cruzada (Modelo Final)** | Texto + Imagen | **0.903** | **0.901** | **78.1 %** |

* **Cobertura y Automatización (`τ_auto = 0.68`):** El **88.8 %** de los tickets se deriva automáticamente con una exactitud de **95.4 %**; el **11.2 %** restante pasa a revisión humana.
* **Detección de Contradicciones:** Intercepta el **64.9 %** de los pares contradictorios en prueba con solo **4.4 %** de falsas alarmas.
* **Latencia de Inferencia:** `12.8 ms` por ticket en GPU (Tesla T4) y `~420 ms` con imagen (`~115 ms` sin imagen) en CPU.

---

## Estructura del Repositorio

```text
ProyectoSistemaModal/
├── app.py                   # Aplicación web principal en Streamlit (interfaz y roles)
├── p5_modelos.py            # Definición de arquitecturas PyTorch (DistilBERT, ResNet-50, Fusión)
├── p5_utils.py              # Funciones auxiliares de preprocesamiento, inferencia y reglas
├── dataset_tools.py         # Herramientas de limpieza, partición sin fuga y validación de datos
├── manifiesto_imagenes.py   # Control y trazabilidad de las 915 imágenes del dataset
├── medir_latencia.py        # Benchmark de tiempos de inferencia en CPU/GPU
├── probar_reales.py         # Script de evaluación sobre casos de prueba difíciles
├── tickets_reales.csv       # Conjunto de casos difíciles para carga masiva y validación
├── helpdesk.db              # Base de datos SQLite (generada automáticamente al iniciar)
├── artefactos/              # Pesos entrenados (.pt), vectorizadores, config.json y resultados.json
├── dataset/                 # Imágenes y manifiestos del corpus DS-MesaTI
├── evidencias/              # Imágenes adjuntas cargadas desde la interfaz web
└── resultados/              # Gráficos, matrices de confusión y métricas exportadas
