"""
Mesa de Ayuda TI inteligente - Prototipo multimodal (texto + fotografia) con roles.

Ejecutar:  python -m streamlit run app.py
Requiere en la misma carpeta: p5_utils.py, p5_modelos.py y la carpeta artefactos/ (la genera el notebook).
No requiere instalar nada extra: la base de datos es SQLite (viene con Python) y se crea sola (helpdesk.db).

Cuentas de demostracion (se crean la primera vez):
    administrador  ->  admin / admin123
    colaborador    ->  colaborador / demo123
"""
import os
import json
import hashlib
import secrets
import sqlite3
import datetime as dt
from contextlib import closing
from html import escape as esc

import numpy as np
import pandas as pd
import streamlit as st
from PIL import Image

_TEMA_TOML = """[theme]
base = "light"
primaryColor = "#13476b"
backgroundColor = "#f4f6f9"
secondaryBackgroundColor = "#ffffff"
textColor = "#14202e"
font = "sans serif"

[theme.sidebar]
backgroundColor = "#0b2545"
secondaryBackgroundColor = "#13335a"
textColor = "#e8eef5"
primaryColor = "#5fd0c5"

[browser]
gatherUsageStats = false
"""


def _asegurar_tema():
    """Crea .streamlit/config.toml (tema profesional) la primera vez. Devuelve True si lo acaba de crear."""
    ruta = os.path.join(".streamlit", "config.toml")
    if os.path.exists(ruta):
        return False
    try:
        os.makedirs(".streamlit", exist_ok=True)
        with open(ruta, "w", encoding="utf-8") as f:
            f.write(_TEMA_TOML)
        return True
    except OSError:
        return False


TEMA_NUEVO = _asegurar_tema()


def _favicon():
    from PIL import ImageDraw
    im = Image.new("RGBA", (64, 64), (0, 0, 0, 0))
    d = ImageDraw.Draw(im)
    d.rounded_rectangle([0, 0, 63, 63], radius=15, fill=(19, 71, 107, 255))
    d.arc([12, 9, 52, 49], 195, 345, fill=(95, 208, 197, 255), width=5)
    d.line([(20, 35), (29, 44), (45, 24)], fill=(255, 255, 255, 255), width=6, joint="curve")
    return im


st.set_page_config(page_title="Mesa de Ayuda TI | Global Tech", page_icon=_favicon(), layout="wide", initial_sidebar_state="expanded")

CARPETA = os.environ.get("P5_ARTEFACTOS", "artefactos")
DB_PATH = os.environ.get("P5_DB", "helpdesk.db")
DIR_IMG = "evidencias"
os.makedirs(DIR_IMG, exist_ok=True)

TIPOS = ["equipo_computo", "pantalla_monitor", "perifericos_impresoras", "red_conectividad", "energia_ups", "climatizacion_hvac",
         "servidores_rack", "error_software", "acceso_credenciales", "almacenamiento", "otros_fuera_de_alcance"]
TIPO_ES = {"equipo_computo": "Equipo de cómputo", "pantalla_monitor": "Pantalla / monitor", "perifericos_impresoras": "Periféricos e impresoras",
           "red_conectividad": "Red y conectividad", "energia_ups": "Energía y UPS", "climatizacion_hvac": "Climatización / HVAC",
           "servidores_rack": "Servidores y rack", "error_software": "Error de software", "acceso_credenciales": "Acceso y credenciales",
           "almacenamiento": "Almacenamiento", "otros_fuera_de_alcance": "Otros / fuera de alcance"}
AREAS = ["Soporte técnico en sitio", "Soporte en sitio - Periféricos y pantallas", "Redes y comunicaciones", "Infraestructura y facilities",
         "Operaciones de data center", "Soporte de aplicaciones", "Seguridad y accesos", "Infraestructura y almacenamiento",
         "Mesa de ayuda N1 (triaje manual)"]
PRIORIDADES = ["Alta", "Media", "Baja"]
ESTADOS = ["Asignado", "Pendiente de revisión", "Revisado y asignado", "En atención", "Resuelto"]
ABIERTOS = ("Asignado", "Revisado y asignado", "En atención")
ROLES = ["Colaborador", "Técnico", "Administrador"]
DEFAULT_CFG = {"tau_auto": 0.80, "tau_texto": 0.60, "tau_imagen": 0.60, "sla_alta": 4.0, "sla_media": 24.0, "sla_baja": 72.0}
# Técnicos de demostración (uno por área, y dos en soporte en sitio para mostrar el reparto de carga). Clave: tecnico123
TECNICOS_DEMO = [("tec.sitio", "Carlos Quispe", AREAS[0]), ("tec.sitio2", "Ana Torres", AREAS[0]), ("tec.perifericos", "Rosa Mendoza", AREAS[1]),
                 ("tec.redes", "Jorge Huamán", AREAS[2]), ("tec.infra", "Lucía Paredes", AREAS[3]), ("tec.datacenter", "Miguel Castro", AREAS[4]),
                 ("tec.apps", "Andrea Flores", AREAS[5]), ("tec.seguridad", "Diego Salazar", AREAS[6]), ("tec.storage", "Valeria Rojas", AREAS[7]),
                 ("tec.n1", "Pedro Vargas", AREAS[8])]
EXT_IMG = ["jpg", "jpeg", "png", "webp"]
NOMBRE_SISTEMA = "Mesa de Ayuda TI"
EMPRESA = "Global Tech Solutions S.A.C."
CONTACTO_CORREO = "soporte.ti@globaltech.pe"      # datos de ejemplo: cambialos por los reales
CONTACTO_FONO = "Anexo 100 · Mesa de ayuda"
CONTACTO_HORARIO = "Lunes a viernes, 8:00 a 18:00"


def tes(t):
    return TIPO_ES.get(t, t)


def vacio(x):
    return x is None or x == "" or (isinstance(x, float) and np.isnan(x))


# ============================================================================= ESTILO
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=IBM+Plex+Sans:wght@400;500;600;700&display=swap');
html, body, .stApp, button, input, textarea, select {font-family: 'IBM Plex Sans', system-ui, sans-serif;}
.stApp {background: #f4f6f9;}
.block-container {padding-top: 2.2rem; padding-bottom: 3rem; max-width: 1240px;}
[data-testid="stToolbar"], .stDeployButton, #MainMenu, footer, [data-testid="stDecoration"] {display: none !important;}
header[data-testid="stHeader"] {background: transparent;}

/* ---------- portada ---------- */
.topnav {position: fixed; top: 0; left: 0; right: 0; height: 66px; background: #14161b; z-index: 9999; border-bottom: 3px solid #1b6a73;}
.topnav-in {max-width: 1240px; margin: 0 auto; padding: 0 2rem; height: 100%; display: flex; align-items: center; justify-content: space-between;}
.topnav, .topnav .brand * {color: #ffffff;}
.topnav .brand > div {margin: 0;}
.topnav .tn-links {display: flex; align-items: center;}
.topnav .tn-links a {color: #dfe6ee !important; text-decoration: none; font-weight: 500; font-size: .93rem; margin-left: 28px;}
.topnav .tn-links a:hover {color: #5fd0c5 !important;}
.topnav .tn-links a.tn-btn {background: #1b6a73; color: #ffffff !important; padding: 8px 18px; border-radius: 8px; font-weight: 600; font-size: .9rem;}
.topnav .tn-links a.tn-btn:hover {background: #23838e; color: #ffffff !important;}
.hero-txt {padding-top: 22px;}
.hero-txt h1 {color: #ffffff !important; font-size: 2.75rem; line-height: 1.1; font-weight: 700; margin: 0 0 16px 0; padding: 0; letter-spacing: -0.015em;}
.hero-txt p.lead {color: #d3e3ee !important; font-size: 1.1rem; line-height: 1.6; max-width: 31em; margin: 0 0 30px 0;}
.feat {display: flex; gap: 14px; align-items: flex-start; margin-bottom: 18px;}
.feat .ic {flex: 0 0 42px; height: 42px; border-radius: 10px; background: rgba(95,208,197,.16); border: 1px solid rgba(95,208,197,.38); display: flex; align-items: center; justify-content: center;}
.feat b {color: #ffffff; display: block; font-size: 1rem; margin-bottom: 1px;}
.feat span {color: #bfd3e2; font-size: .92rem; line-height: 1.45; display: block;}
.seccion {margin-top: 44px;}
.seccion h2 {font-size: 1.55rem; margin: 0 0 4px 0; padding: 0; color: #0b2545; font-weight: 700;}
.seccion .sub {color: #5b6b7e; margin: 0 0 20px 0;}
.grid3 {display: grid; grid-template-columns: repeat(3, 1fr); gap: 18px;}
.grid2 {display: grid; grid-template-columns: repeat(2, 1fr); gap: 18px;}
.paso {background: #ffffff; border: 1px solid #e3e8ef; border-radius: 14px; padding: 22px; box-shadow: 0 1px 2px rgba(16,24,40,.04);}
.paso .n {width: 34px; height: 34px; border-radius: 50%; background: #13476b; color: #fff; font-weight: 700; display: flex; align-items: center; justify-content: center; margin-bottom: 12px;}
.paso h4 {margin: 0 0 6px 0; font-size: 1.05rem; color: #0b2545; padding: 0;}
.paso p {margin: 0; color: #5b6b7e; font-size: .93rem; line-height: 1.5;}
.paso ul {margin: 8px 0 0 0; padding-left: 18px; color: #3d4f63; font-size: .92rem; line-height: 1.7;}
.cat {display: inline-block; background: #ffffff; border: 1px solid #d6dee9; color: #26394f; border-radius: 10px; padding: 8px 15px; margin: 0 8px 10px 0; font-size: .92rem;}
.footer {position: relative; left: 50%; right: 50%; margin-left: -50vw; margin-right: -50vw; width: 100vw; background: #14161b; margin-top: 52px; padding: 34px 0 16px 0; border-top: 3px solid #1b6a73;}
.footer-in {max-width: 1240px; margin: 0 auto; padding: 0 2rem; display: grid; grid-template-columns: 1.5fr 1fr 1.2fr; gap: 30px;}
.footer h5 {color: #5fd0c5; margin: 0 0 10px 0; font-size: .95rem; padding: 0;}
.footer a, .footer p {color: #cfd6df !important; font-size: .88rem; margin: 0 0 6px 0; display: block; text-decoration: none;}
.footer .brand * {color: #ffffff;}
.footer .copy {max-width: 1240px; margin: 22px auto 0 auto; padding: 14px 2rem 0 2rem; border-top: 1px solid rgba(255,255,255,.1); font-size: .8rem; color: #8d99a8;}
@media (max-width: 900px) {.grid3, .grid2, .footer-in {grid-template-columns: 1fr;} .topnav .tn-links a:not(.tn-btn) {display: none;}}
[data-testid="stVerticalBlockBorderWrapper"] {background: #ffffff; border-radius: 14px; box-shadow: 0 6px 22px rgba(16,24,40,.07);}
.st-key-loginbox {background: #ffffff !important; border-radius: 16px !important; border: 1px solid #e3e8ef !important; box-shadow: 0 18px 44px rgba(0,0,0,.35) !important; padding: 10px 14px 6px 14px !important;}
.st-key-loginbox label, .st-key-loginbox h3 {color: #14202e;}
.st-key-loginbox [data-testid="stMarkdownContainer"] p {color: #14202e;}
.st-key-loginbox button[kind="primary"] p, .st-key-loginbox button[kind="primaryFormSubmit"] p, .st-key-loginbox button[kind="secondaryFormSubmit"] p {color: #ffffff !important;}
.st-key-loginbox button[role="tab"] {color: #33465c !important;}
.st-key-loginbox button[role="tab"][aria-selected="true"] {color: #13476b !important; font-weight: 600;}
[data-testid="stTextInputRootElement"], [data-testid="stTextAreaRootElement"], [data-testid="stNumberInputContainer"], div[data-baseweb="select"] > div {border: 1px solid #c3cedc !important; background: #ffffff !important; border-radius: 8px !important;}
[data-testid="stTextInputRootElement"]:focus-within, [data-testid="stTextAreaRootElement"]:focus-within {border-color: #13476b !important; box-shadow: 0 0 0 2px rgba(19,71,107,.15);}
.st-key-loginbox {background: #ffffff !important; border-radius: 16px !important; border: 1px solid #e3e8ef !important; box-shadow: 0 18px 44px rgba(0,0,0,.35) !important; padding: 10px 14px 6px 14px !important;}
.st-key-loginbox label, .st-key-loginbox h3 {color: #14202e;}
.st-key-loginbox [data-testid="stMarkdownContainer"] p {color: #14202e;}
.st-key-loginbox button[kind="primary"] p, .st-key-loginbox button[kind="primaryFormSubmit"] p, .st-key-loginbox button[kind="secondaryFormSubmit"] p {color: #ffffff !important;}
.st-key-loginbox button[role="tab"] {color: #33465c !important;}
.st-key-loginbox button[role="tab"][aria-selected="true"] {color: #13476b !important; font-weight: 600;}
div[data-baseweb="input"], div[data-baseweb="textarea"], div[data-baseweb="select"] > div {border: 1px solid #cdd6e2 !important; background: #ffffff !important; border-radius: 8px !important;}
div[data-baseweb="input"]:focus-within, div[data-baseweb="textarea"]:focus-within {border-color: #13476b !important; box-shadow: 0 0 0 2px rgba(19,71,107,.15);}


/* ---------- barra lateral fija (siempre visible) ---------- */
@media (min-width: 900px) {
section[data-testid="stSidebar"] {min-width: 290px !important; width: 290px !important; transform: none !important; margin-left: 0 !important; visibility: visible !important;}
[data-testid="stSidebarCollapseButton"], [data-testid="stSidebarCollapsedControl"], [data-testid="stExpandSidebarButton"] {display: none !important;}
}
.sb-user {display: flex; align-items: center; gap: 12px; padding: 12px 14px; margin: 8px 0 14px 0; border-radius: 12px; background: rgba(255,255,255,.07); border: 1px solid rgba(255,255,255,.14);}
.sb-user .av {flex: 0 0 40px; height: 40px; border-radius: 50%; background: #1b6a73; color: #ffffff; font-weight: 700; display: flex; align-items: center; justify-content: center; letter-spacing: .03em;}
.sb-user .hola {font-weight: 600; line-height: 1.2; font-size: .95rem;} .sb-user .rol {font-size: .78rem; opacity: .72; margin-top: 2px;}
.sb-badge {display: flex; justify-content: space-between; align-items: center; margin: 14px 4px 6px 4px; padding: 10px 14px; border-radius: 10px; background: rgba(224,160,48,.16); border: 1px solid rgba(224,160,48,.45); font-size: .86rem;}
.sb-badge b {font-size: 1.15rem; color: #f3c46b;}
.st-key-logout button {background: #b3394a !important; border: none !important; color: #ffffff !important;}
.st-key-logout button:hover {background: #c9455a !important;}
.st-key-logout button p {color: #ffffff !important; font-weight: 600;}

/* ---------- portada: botones y escena ---------- */
.cta-row {display: flex; gap: 14px; margin-top: 8px; flex-wrap: wrap;}
.btn-p, .btn-g {display: inline-block; padding: 12px 26px; border-radius: 10px; font-weight: 600; font-size: .98rem; text-decoration: none !important;}
.btn-p {background: #1b6a73; color: #ffffff !important;} .btn-p:hover {background: #23838e;}
.btn-g {border: 1px solid rgba(255,255,255,.55); color: #ffffff !important;} .btn-g:hover {background: rgba(255,255,255,.1);}
.escena {display: flex; align-items: center; justify-content: center; padding-top: 6px;}
.escena svg {width: 100%; max-width: 520px; height: auto; filter: drop-shadow(0 18px 40px rgba(0,0,0,.35));}
.acc-logo {display: flex; justify-content: center; margin: 4px 0 8px 0;}
.acc-tit {text-align: center; margin: 0; padding: 0; color: #0b2545; font-size: 1.55rem; font-weight: 700;}
.acc-sub {text-align: center; color: #5b6b7e; margin: 2px 0 12px 0; font-size: .93rem;}
.acc-alt {text-align: center; color: #5b6b7e; font-size: .9rem; margin: 6px 0 4px 0;}
.acc-alt a {color: #13476b !important; font-weight: 600; text-decoration: none;}
.st-key-loginbox .acc-sub, .st-key-loginbox .acc-alt {color: #5b6b7e !important;}
.st-key-loginbox .acc-tit {color: #0b2545 !important;}
.st-key-loginbox {padding-bottom: 14px !important;}

/* ---------- aplicacion ---------- */
.titulo-pag {background: linear-gradient(135deg, #0b2545 0%, #13476b 70%, #1b6a73 100%); border-radius: 12px; padding: 22px 28px; margin: 0 0 22px 0; border-bottom: 3px solid #5fd0c5;}
.titulo-pag h1 {font-size: 1.7rem; margin: 0; padding: 0; font-weight: 700; letter-spacing: -0.01em; color: #ffffff !important;}
.titulo-pag p {color: #cfe0ec; margin: 4px 0 0 0;}
.sb-rol {font-size: .72rem; letter-spacing: .04em; text-transform: uppercase; color: #5fd0c5; margin: 2px 0 10px 0; font-weight: 600;}
.tarjeta {background: #ffffff; border: 1px solid #e3e8ef; border-radius: 12px; padding: 14px 16px; box-shadow: 0 1px 2px rgba(16,24,40,.05); height: 100%;}
.tarjeta .t {font-size: .78rem; color: #5b6b7e; margin-bottom: 3px;}
.tarjeta .v {font-size: 1.2rem; font-weight: 700; color: #0b2545; line-height: 1.25;}
.tarjeta .prio-Alta {color: #c0392b !important;} .tarjeta .prio-Media {color: #b9770e !important;} .tarjeta .prio-Baja {color: #1e8449 !important;}
.kpi {background: #ffffff; border: 1px solid #e3e8ef; border-radius: 12px; padding: 14px 16px; box-shadow: 0 1px 2px rgba(16,24,40,.05); min-height: 98px;}
.kpi .k {font-size: .78rem; color: #5b6b7e; margin-bottom: 4px;}
.kpi .n {font-size: 1.7rem; font-weight: 700; color: #0b2545; line-height: 1.1;}
.badge {display: inline-block; padding: 3px 13px; border-radius: 999px; font-size: .82rem; font-weight: 600; vertical-align: middle;}
.b-Asignado {background: #dbeafe; color: #1e40af;} .b-Pendiente {background: #fde9c8; color: #8a5300;}
.b-Revisado {background: #d6f2e1; color: #17653a;} .b-Resuelto {background: #e2e5ea; color: #3a4452;} .b-Atencion {background: #e0e7ff; color: #3730a3;}
.tarjeta .sla-t-venc {color: #c0392b !important;} .tarjeta .sla-t-por {color: #b9770e !important;} .tarjeta .sla-t-ok {color: #1e8449 !important;}
.timeline {margin: 6px 0 16px 6px; border-left: 2px solid #d5dce6; padding-left: 18px;}
.timeline .ev {position: relative; margin-bottom: 14px; font-size: .93rem;} .timeline .ev-dot {position: absolute; left: -25px; top: 5px; width: 10px; height: 10px; border-radius: 50%; background: #1b6a73;}
.timeline .det {color: #3d4f63; font-size: .88rem;} .timeline .ev-meta {color: #8593a5; font-size: .78rem;}
.aviso {border-left: 5px solid; padding: 10px 14px; border-radius: 6px; background: #ffffff; margin: 8px 0 12px 0; border-top: 1px solid #e3e8ef; border-right: 1px solid #e3e8ef; border-bottom: 1px solid #e3e8ef;}
.aviso-ok {border-left-color: #2fa36b;} .aviso-rev {border-left-color: #e0a030;}
.tracker {display: flex; margin: 14px 0 18px 0;}
.paso-t {flex: 1; position: relative; text-align: center; font-size: .8rem; color: #8593a5;}
.paso-t .pt-dot {display: block; width: 16px; height: 16px; border-radius: 50%; background: #d5dce6; margin: 0 auto 6px auto; position: relative; z-index: 1;}
.paso-t:not(:first-child)::before {content: ""; position: absolute; top: 7px; left: -50%; width: 100%; height: 2px; background: #d5dce6;}
.paso-t.ok {color: #14202e;} .paso-t.ok .pt-dot {background: #1b6a73;} .paso-t.ok:not(:first-child)::before {background: #1b6a73;}
.paso-t.rev {color: #8a5300; font-weight: 600;} .paso-t.rev .pt-dot {background: #e0a030;} .paso-t.rev:not(:first-child)::before {background: #1b6a73;}

/* ---------- barra lateral ---------- */
.usuario-box {border: 1px solid rgba(255,255,255,.18); border-radius: 10px; padding: 10px 14px; margin: 6px 0 14px 0; background: rgba(255,255,255,.06);}
.usuario-box .n {font-weight: 600;} .usuario-box .r {font-size: .8rem; opacity: .75;}
[data-testid="stSidebar"] [role="radiogroup"] {gap: 2px;}
[data-testid="stSidebar"] [data-testid="stRadioOption"] {padding: 9px 12px; border-radius: 8px; width: 100%; cursor: pointer; margin: 0;}
[data-testid="stSidebar"] [data-testid="stRadioOption"]:hover {background: rgba(255,255,255,.08);}
[data-testid="stSidebar"] [data-testid="stRadioOption"][data-selected="true"] {background: rgba(95,208,197,.22); box-shadow: inset 3px 0 0 #5fd0c5;}
[data-testid="stSidebar"] [data-testid="stRadioOption"][data-selected="true"] p {font-weight: 600;}
[data-testid="stSidebar"] [data-testid="stRadioOption"] > div > div:first-child {display: none;}
</style>
""", unsafe_allow_html=True)



def _logo_personal():
    """Si pones un archivo logo.png / logo.jpg / logo.svg junto a app.py, se usa en lugar del logo incluido."""
    import base64
    for n, mime in (("logo.png", "image/png"), ("logo.jpg", "image/jpeg"), ("logo.jpeg", "image/jpeg"), ("logo.svg", "image/svg+xml")):
        if os.path.exists(n):
            return "data:%s;base64,%s" % (mime, base64.b64encode(open(n, "rb").read()).decode())
    return None


def marca_html(tam=44):
    propio = _logo_personal()
    if propio:
        return "<img src='%s' style='height:%dpx;border-radius:8px'>" % (propio, tam)
    return ("<svg width='%d' height='%d' viewBox='0 0 64 64' xmlns='http://www.w3.org/2000/svg'>"
            "<rect width='64' height='64' rx='15' fill='#13476b'/>"
            "<path d='M17 30a15 15 0 0 1 30 0' stroke='#5fd0c5' stroke-width='5' fill='none' stroke-linecap='round'/>"
            "<rect x='11' y='28' width='9' height='15' rx='4.5' fill='#5fd0c5'/>"
            "<rect x='44' y='28' width='9' height='15' rx='4.5' fill='#5fd0c5'/>"
            "<path d='M48 43q0 9-13 9' stroke='#5fd0c5' stroke-width='4' fill='none' stroke-linecap='round'/>"
            "<circle cx='33' cy='52' r='3.5' fill='#ffffff'/>"
            "<path d='M24 33l6 6 11-12' stroke='#ffffff' stroke-width='4.5' fill='none' stroke-linecap='round' stroke-linejoin='round'/>"
            "</svg>" % (tam, tam))


def logo_html(tam=44, grande=False):
    t1, t2 = ("1.7rem", ".95rem") if grande else ("1.05rem", ".78rem")
    return ("<div style='display:flex;align-items:center;gap:12px;margin-bottom:6px'>%s"
            "<div style='line-height:1.15'><div style='font-weight:700;font-size:%s'>%s</div>"
            "<div style='opacity:.7;font-size:%s'>%s</div></div></div>" % (marca_html(tam), t1, NOMBRE_SISTEMA, t2, EMPRESA))


# ============================================================================= BASE DE DATOS (SQLite)
def ejecutar(sql, params=()):
    with closing(sqlite3.connect(DB_PATH)) as con:
        cur = con.execute(sql, params)
        con.commit()
        return cur.lastrowid


def consulta(sql, params=()):
    with closing(sqlite3.connect(DB_PATH)) as con:
        return pd.read_sql_query(sql, con, params=params)


def hash_clave(clave, sal_hex):
    return hashlib.pbkdf2_hmac("sha256", clave.encode("utf-8"), bytes.fromhex(sal_hex), 120_000).hex()


def crear_usuario(usuario, nombre, clave, rol, area=""):
    sal = secrets.token_hex(16)
    ejecutar("INSERT INTO usuarios(usuario,nombre,rol,sal,clave,creado,area) VALUES (?,?,?,?,?,?,?)",
             (usuario.strip().lower(), nombre.strip(), rol, sal, hash_clave(clave, sal), dt.datetime.now().strftime("%Y-%m-%d %H:%M"), area or ""))


def _migrar(con):
    def cols(t):
        return {r[1] for r in con.execute("PRAGMA table_info(%s)" % t)}
    if "area" not in cols("usuarios"):
        con.execute("ALTER TABLE usuarios ADD COLUMN area TEXT DEFAULT ''")
    for c in ("asignado_a", "vence", "resuelto", "solucion"):
        if c not in cols("tickets"):
            con.execute("ALTER TABLE tickets ADD COLUMN %s TEXT DEFAULT ''" % c)


def init_db():
    with closing(sqlite3.connect(DB_PATH)) as con:
        con.executescript("""
        CREATE TABLE IF NOT EXISTS usuarios(
            id INTEGER PRIMARY KEY AUTOINCREMENT, usuario TEXT UNIQUE NOT NULL, nombre TEXT NOT NULL,
            rol TEXT NOT NULL, sal TEXT NOT NULL, clave TEXT NOT NULL, creado TEXT NOT NULL);
        CREATE TABLE IF NOT EXISTS tickets(
            id INTEGER PRIMARY KEY AUTOINCREMENT, creado TEXT NOT NULL, usuario TEXT NOT NULL, texto TEXT NOT NULL,
            imagen TEXT DEFAULT '', tipo TEXT, componente TEXT, prioridad TEXT, area TEXT, conf REAL, ruta TEXT,
            auto INTEGER, estado TEXT, detalle TEXT, tipo_final TEXT, prioridad_final TEXT, area_final TEXT,
            revisado_por TEXT, nota TEXT, actualizado TEXT);
        CREATE TABLE IF NOT EXISTS config(clave TEXT PRIMARY KEY, valor REAL NOT NULL);
        CREATE TABLE IF NOT EXISTS eventos(
            id INTEGER PRIMARY KEY AUTOINCREMENT, ticket_id INTEGER NOT NULL, fecha TEXT NOT NULL, usuario TEXT, accion TEXT NOT NULL, detalle TEXT DEFAULT '');
        """)
        _migrar(con)
        con.commit()
    if consulta("SELECT COUNT(*) AS n FROM usuarios").iloc[0, 0] == 0:
        crear_usuario("admin", "Administrador de la mesa de ayuda", "admin123", "Administrador")
        crear_usuario("colaborador", "Colaborador de demostración", "demo123", "Colaborador")
    if consulta("SELECT COUNT(*) AS n FROM usuarios WHERE rol='Técnico'").iloc[0, 0] == 0:
        for usr, nom, ar in TECNICOS_DEMO:
            try:
                crear_usuario(usr, nom, "tecnico123", "Técnico", ar)
            except sqlite3.IntegrityError:
                pass


# ----------------------------------------------------------------------------- derivación, plazos (SLA) y seguimiento
FMT = "%Y-%m-%d %H:%M:%S"


def ahora():
    return dt.datetime.now().strftime(FMT)


def fmt_fecha(x):
    try:
        return dt.datetime.strptime(x, FMT).strftime("%d/%m %H:%M")
    except (TypeError, ValueError):
        return "—"


def evento(tid, usuario, accion, detalle=""):
    ejecutar("INSERT INTO eventos(ticket_id,fecha,usuario,accion,detalle) VALUES (?,?,?,?,?)", (int(tid), ahora(), usuario, accion, detalle))


def nombres_usuarios():
    d = consulta("SELECT usuario, nombre FROM usuarios")
    return dict(zip(d["usuario"], d["nombre"]))


def calcular_vence(creado, prioridad):
    horas = cfg_get().get("sla_" + str(prioridad).lower(), 24.0)
    return (dt.datetime.strptime(creado, FMT) + dt.timedelta(hours=float(horas))).strftime(FMT)


def estado_sla(estado, creado, vence, resuelto):
    if vacio(vence):
        return ""
    v = dt.datetime.strptime(vence, FMT)
    if estado == "Resuelto":
        r = dt.datetime.strptime(resuelto, FMT) if not vacio(resuelto) else None
        return "Cumplido" if (r is None or r <= v) else "Fuera de plazo"
    n = dt.datetime.now()
    if n > v:
        return "Vencido"
    total = (v - dt.datetime.strptime(creado, FMT)).total_seconds()
    return "Por vencer" if (v - n).total_seconds() < 0.25 * total else "En plazo"


SLA_CLASE = {"Vencido": "sla-t-venc", "Fuera de plazo": "sla-t-venc", "Por vencer": "sla-t-por", "En plazo": "sla-t-ok", "Cumplido": "sla-t-ok"}


def elegir_tecnico(area):
    """Deriva al técnico del área con menos tickets abiertos (reparto de carga). None si el área no tiene técnicos."""
    tec = consulta("SELECT usuario FROM usuarios WHERE rol='Técnico' AND area=?", (area,))
    if tec.empty:
        return None
    carga = consulta("SELECT asignado_a, COUNT(*) AS n FROM tickets WHERE estado IN (?,?,?) GROUP BY asignado_a", ABIERTOS)
    c = dict(zip(carga["asignado_a"], carga["n"]))
    return min(tec["usuario"], key=lambda x: (c.get(x, 0), x))


def derivar(tid, area, por):
    tec = elegir_tecnico(area)
    ejecutar("UPDATE tickets SET asignado_a=?, actualizado=? WHERE id=?", (tec or "", ahora(), int(tid)))
    nom = nombres_usuarios()
    evento(tid, por, "Derivado a %s" % area,
           ("Asignado a %s (el técnico del área con menos carga)" % nom.get(tec, tec)) if tec else "El área no tiene técnicos: queda en la cola del área")
    return tec


def _defaults_modelo():
    """Umbrales calibrados por el notebook (artefactos/config.json); si no existen, valores por defecto."""
    p = os.path.join(CARPETA, "config.json")
    d = dict(DEFAULT_CFG)
    if os.path.exists(p):
        try:
            c = json.load(open(p, encoding="utf-8"))
            for k in d:
                if k in c:
                    d[k] = float(c[k])
        except (OSError, ValueError):
            pass
    return d


def cfg_get():
    d = consulta("SELECT clave, valor FROM config")
    d = dict(zip(d["clave"], d["valor"]))
    base = _defaults_modelo()
    return {k: float(d.get(k, v)) for k, v in base.items()}


def cfg_set(valores):
    for k, v in valores.items():
        ejecutar("INSERT INTO config(clave,valor) VALUES (?,?) ON CONFLICT(clave) DO UPDATE SET valor=excluded.valor", (k, float(v)))


def a_json(o):
    def f(x):
        if isinstance(x, np.floating):
            return float(x)
        if isinstance(x, np.integer):
            return int(x)
        if isinstance(x, np.ndarray):
            return x.tolist()
        return str(x)
    return json.dumps(o, default=f, ensure_ascii=False)


def registrar_ticket(usuario, texto, imagen, r):
    auto = r["ruta"] == "Enrutamiento automatico"
    estado = "Asignado" if auto else "Pendiente de revisión"
    creado = ahora()
    tid = ejecutar(
        "INSERT INTO tickets(creado,usuario,texto,tipo,componente,prioridad,area,conf,ruta,auto,estado,detalle,actualizado,vence) "
        "VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
        (creado, usuario, texto.strip(), r["tipo"], r.get("componente") or "", r["prioridad"], r["area"],
         float(r["conf_global"]), r["ruta"], int(auto), estado, a_json(r), creado, calcular_vence(creado, r["prioridad"])))
    if imagen is not None:
        ruta = os.path.join(DIR_IMG, "TK-%05d.jpg" % tid)
        imagen.convert("RGB").save(ruta, quality=90)
        ejecutar("UPDATE tickets SET imagen=? WHERE id=?", (ruta, tid))
    evento(tid, usuario, "Ticket registrado", "Con fotografía adjunta" if imagen is not None else "Solo texto")
    evento(tid, "Sistema", "Clasificado por la IA", "%s · prioridad %s · confianza %.0f %%" % (tes(r["tipo"]), r["prioridad"], r["conf_global"] * 100))
    if auto:
        derivar(tid, r["area"], "Sistema")
    else:
        evento(tid, "Sistema", "Enviado a revisión humana", ruta_txt(r["ruta"]))
    return tid


def cargar_tickets(where="", params=()):
    df = consulta("SELECT * FROM tickets %s ORDER BY id DESC" % where, params)
    if df.empty:
        return df
    df["codigo"] = df["id"].map(lambda i: "TK-%05d" % i)
    for base in ("tipo", "prioridad", "area"):
        df[base + "_v"] = [b if vacio(f) else f for f, b in zip(df[base + "_final"], df[base])]
    nom = nombres_usuarios()
    df["atiende"] = df["asignado_a"].map(lambda x: nom.get(x, x) if not vacio(x) else "Sin asignar")
    df["sla"] = [estado_sla(e, c, v, r) for e, c, v, r in zip(df["estado"], df["creado"], df["vence"], df["resuelto"])]
    return df


def tabla_vista(df):
    return pd.DataFrame({
        "Código": df["codigo"], "Fecha": df["creado"].str[:16], "Usuario": df["usuario"],
        "Descripción": df["texto"].str.slice(0, 70), "Tipo": df["tipo_v"].map(tes), "Prioridad": df["prioridad_v"],
        "Área": df["area_v"], "Confianza": (df["conf"] * 100).round(0).astype(int).astype(str) + " %", "Estado": df["estado"],
        "Atiende": df["atiende"], "Plazo": df["vence"].map(fmt_fecha), "SLA": df["sla"]})


# ============================================================================= MODELO (IA)
@st.cache_resource(show_spinner="Cargando modelos de IA (DistilBERT + ResNet-50 + fusión)...")
def cargar_sistema(carpeta):
    from p5_modelos import SistemaMultimodal
    return SistemaMultimodal(carpeta)


def superponer_mapa(img, att, alpha=0.5):
    import matplotlib
    matplotlib.use("Agg")
    from matplotlib import cm
    im = img.convert("RGB").resize((320, 320))
    a = (att - att.min()) / (att.max() - att.min() + 1e-9)
    a = np.array(Image.fromarray((a * 255).astype(np.uint8)).resize((320, 320), Image.BILINEAR)) / 255.0
    calor = (cm.jet(a)[:, :, :3] * 255).astype(np.uint8)
    return Image.blend(im, Image.fromarray(calor), alpha)


# ============================================================================= COMPONENTES VISUALES
def tarjeta(titulo, valor, clase=""):
    st.markdown("<div class='tarjeta'><div class='t'>%s</div><div class='v %s'>%s</div></div>" % (titulo, clase, valor), unsafe_allow_html=True)


def badge_estado(estado):
    k = {"Asignado": "Asignado", "Pendiente de revisión": "Pendiente", "Revisado y asignado": "Revisado", "En atención": "Atencion", "Resuelto": "Resuelto"}.get(estado, "Asignado")
    return "<span class='badge b-%s'>%s</span>" % (k, estado)


def ruta_txt(ruta):
    if "conflicto" in ruta:
        return "Revisión humana: el texto y la imagen no coinciden"
    if "baja confianza" in ruta:
        return "Revisión humana: confianza insuficiente"
    return "Enrutamiento automático"


SUBTITULOS = {
    "Nuevo ticket": "Describe el problema y adjunta una fotografía si la tienes.",
    "Mis tickets": "Historial de tus solicitudes y su estado actual.",
    "Panel general": "Resumen de la operación de la mesa de ayuda.",
    "Bandeja de tickets": "Todos los tickets registrados, con filtros y detalle.",
    "Usuarios": "Cuentas con acceso al sistema.",
    "Mis asignaciones": "Tickets derivados a ti, ordenados por plazo de atención.",
    "Cola de mi área": "Tickets abiertos de tu área; puedes tomar los que aún no tienen responsable.",
    "Equipos y responsables": "Quién atiende cada área y cuánta carga tiene.",
}


def titulo(texto, sub=None):
    sub = SUBTITULOS.get(texto, "") if sub is None else sub
    st.markdown("<div class='titulo-pag'><h1>%s</h1>%s</div>" % (texto, "<p>%s</p>" % sub if sub else ""), unsafe_allow_html=True)


def barras(datos, horizontal=False):
    st.bar_chart(datos, horizontal=horizontal, color="#1b6a73")


def kpi(etiqueta, valor):
    return "<div class='kpi'><div class='k'>%s</div><div class='n'>%s</div></div>" % (etiqueta, valor)


def tracker(estado):
    pasos = ["Recibido", "Clasificado", "Asignado", "En atención", "Resuelto"]
    hecho = {"Pendiente de revisión": 2, "Asignado": 3, "Revisado y asignado": 3, "En atención": 4, "Resuelto": 5}.get(estado, 2)
    html = "<div class='tracker'>"
    for i, p in enumerate(pasos):
        cls, et = ("ok" if i < hecho else "pend"), p
        if estado == "Pendiente de revisión" and i == 2:
            cls, et = "rev", "En revisión"
        html += "<div class='paso-t %s'><span class='pt-dot'></span>%s</div>" % (cls, et)
    return html + "</div>"


def flash():
    if "flash" in st.session_state:
        st.success(st.session_state.pop("flash"))


def mostrar_ticket(tid, tecnico=False):
    df = consulta("SELECT * FROM tickets WHERE id=?", (int(tid),))
    if df.empty:
        st.warning("Ticket no encontrado.")
        return
    t = df.iloc[0]
    det = json.loads(t["detalle"]) if not vacio(t["detalle"]) else {}
    tipo = t["tipo"] if vacio(t["tipo_final"]) else t["tipo_final"]
    prio = t["prioridad"] if vacio(t["prioridad_final"]) else t["prioridad_final"]
    area = t["area"] if vacio(t["area_final"]) else t["area_final"]
    comp = (t["componente"] or "").upper()

    st.markdown("### TK-%05d &nbsp; %s" % (t["id"], badge_estado(t["estado"])), unsafe_allow_html=True)
    st.caption("Registrado el %s por %s" % (t["creado"][:16], t["usuario"]))
    st.markdown(tracker(t["estado"]), unsafe_allow_html=True)

    nom = nombres_usuarios()
    tec_nombre = nom.get(t["asignado_a"], t["asignado_a"]) if not vacio(t["asignado_a"]) else None
    resp = "<b>%s</b>%s" % (area, " (atiende <b>%s</b>)" % tec_nombre if tec_nombre else "")
    if t["estado"] == "Asignado":
        st.markdown("<div class='aviso aviso-ok'>El ticket fue clasificado y derivado automáticamente a %s.</div>" % resp, unsafe_allow_html=True)
    elif t["estado"] == "Pendiente de revisión":
        st.markdown("<div class='aviso aviso-rev'>El ticket quedó registrado y <b>una persona de la mesa de ayuda lo revisará</b> antes de derivarlo.</div>", unsafe_allow_html=True)
    elif t["estado"] == "Revisado y asignado":
        st.markdown("<div class='aviso aviso-ok'>Revisado por la mesa de ayuda y derivado a %s.</div>" % resp, unsafe_allow_html=True)
    elif t["estado"] == "En atención":
        st.markdown("<div class='aviso aviso-ok'><b>%s</b> está atendiendo este ticket (%s).</div>" % (tec_nombre or "Un técnico", area), unsafe_allow_html=True)
    else:
        st.markdown("<div class='aviso aviso-ok'>Ticket resuelto.</div>", unsafe_allow_html=True)

    c = st.columns(4 if comp else 3)
    with c[0]:
        tarjeta("Tipo de incidente", tes(tipo))
    i = 1
    if comp:
        with c[i]:
            tarjeta("Componente", comp)
        i += 1
    with c[i]:
        tarjeta("Prioridad", prio, "prio-" + prio)
    with c[i + 1] if i + 1 < len(c) else c[-1]:
        tarjeta("Área responsable", area)
    sla = estado_sla(t["estado"], t["creado"], t["vence"], t["resuelto"])
    c2 = st.columns(3)
    with c2[0]:
        tarjeta("Atiende", tec_nombre or "Sin asignar")
    with c2[1]:
        tarjeta("Plazo de atención", fmt_fecha(t["vence"]))
    with c2[2]:
        tarjeta("Estado del plazo", sla or "—", SLA_CLASE.get(sla, ""))

    st.write("")
    st.markdown("**Descripción**")
    st.write(t["texto"])
    if not vacio(t["imagen"]) and os.path.exists(t["imagen"]):
        st.image(t["imagen"], caption="Evidencia adjunta", width=360)
    if not vacio(t["nota"]):
        st.markdown("**Nota de la revisión** (%s): %s" % (t["revisado_por"], t["nota"]))
    if t["estado"] == "Resuelto" and not vacio(t.get("solucion")):
        st.markdown("**Solución aplicada:** %s" % t["solucion"])
    ev = consulta("SELECT fecha, usuario, accion, detalle FROM eventos WHERE ticket_id=? ORDER BY id", (int(tid),))
    if not ev.empty:
        st.markdown("**Seguimiento**")
        filas_ev = "".join("<div class='ev'><span class='ev-dot'></span><b>%s</b>%s<div class='ev-meta'>%s &middot; %s</div></div>" % (
            esc(r["accion"]), ("<div class='det'>%s</div>" % esc(r["detalle"])) if r["detalle"] else "", fmt_fecha(r["fecha"]), esc(nom.get(r["usuario"], r["usuario"] or "")))
            for _, r in ev.iterrows())
        st.markdown("<div class='timeline'>%s</div>" % filas_ev, unsafe_allow_html=True)

    if not tecnico:
        return
    st.markdown("---")
    st.markdown("**Análisis de la IA**")
    st.progress(min(max(float(t["conf"]), 0.0), 1.0), text="Confianza global: %.0f %%  ·  %s" % (t["conf"] * 100, ruta_txt(t["ruta"])))
    if det.get("explicacion"):
        st.info("**Verificador de consistencia:** " + det["explicacion"])
    with st.expander("¿Por qué esta prioridad? (reglas explicables)"):
        for m in det.get("motivos_prioridad", []):
            st.write("• " + m)
    if det.get("img_top"):
        m1, m2, m3 = st.columns(3)
        m1.metric("Solo texto", tes(det.get("n1_top", "")), "%.0f %%" % (det.get("n1_conf", 0) * 100), delta_color="off")
        m2.metric("Solo imagen", tes(det["img_top"]), "%.0f %%" % (det.get("img_conf", 0) * 100), delta_color="off")
        if det.get("gate_texto") is not None:
            m3.metric("Peso del texto en la fusión", "%.0f %%" % (det["gate_texto"] * 100), "imagen: %.0f %%" % ((1 - det["gate_texto"]) * 100), delta_color="off")
        if det.get("att_img") is not None and not vacio(t["imagen"]) and os.path.exists(t["imagen"]):
            st.image(superponer_mapa(Image.open(t["imagen"]), np.array(det["att_img"])), caption="Mapa de atención texto→imagen", width=320)
    g1, g2 = st.columns(2)
    with g1:
        fuente = det.get("fusion_probs") or det.get("n1_probs")
        if fuente:
            st.markdown("##### Decisión final (texto + imagen)" if det.get("fusion_probs") else "##### Probabilidad por tipo")
            barras(pd.Series({tes(k): v for k, v in fuente.items()}).sort_values().tail(6), horizontal=True)
    with g2:
        if det.get("baseline_top"):
            st.markdown("##### Solo texto: baseline vs DistilBERT")
            st.write("**Baseline (TF-IDF):** %s (%.0f %%)" % (tes(det["baseline_top"]), det["baseline_conf"] * 100))
            st.write("**DistilBERT:** %s (%.0f %%)" % (tes(det.get("n1_top", "")), det.get("n1_conf", 0) * 100))
        if det.get("prio_probs"):
            st.markdown("**Probabilidad de prioridad**")
            barras(pd.Series(det["prio_probs"]).reindex(PRIORIDADES).fillna(0), horizontal=True)
    st.caption("Latencia de inferencia: %s ms" % det.get("latencia_ms", "—"))


# ============================================================================= PORTADA + LOGIN
@st.cache_data(show_spinner=False)
def _foto_hero():
    """Si pones hero.jpg / hero.png junto a app.py se usa como fondo de la portada."""
    import base64
    for n in ("hero.jpg", "hero.jpeg", "hero.png"):
        if os.path.exists(n):
            im = Image.open(n).convert("RGB")
            im.thumbnail((1800, 900))
            buf = io.BytesIO()
            im.save(buf, "JPEG", quality=80)
            return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode()
    return None


def _css_hero(alto="742px", fijo=False):
    foto = _foto_hero()
    if foto:
        fondo = "linear-gradient(rgba(8,22,44,.80), rgba(8,22,44,.72)), url('%s') center/cover no-repeat" % foto
    else:
        fondo = ("radial-gradient(ellipse at 82% 18%, rgba(27,106,115,.55), transparent 55%), "
                 "repeating-linear-gradient(0deg, rgba(255,255,255,.035) 0 1px, transparent 1px 46px), "
                 "repeating-linear-gradient(90deg, rgba(255,255,255,.035) 0 1px, transparent 1px 46px), "
                 "linear-gradient(135deg, #0b2545 0%, #13476b 62%, #17535f 100%)")
    pos = "position:fixed;top:0;left:0;right:0;bottom:0;" if fijo else "position:absolute;top:0;left:0;right:0;height:%s;" % alto
    css = ("<style>.stApp{position:relative;} .stApp::before{content:'';@@POS@@background:@@FONDO@@;z-index:0;}"
           "[data-testid='stAppViewContainer'], [data-testid='stMain']{position:relative;z-index:1;} header[data-testid='stHeader']{display:none;}"
           "[data-testid='stMain'], section.main{overflow-x:hidden;} section[data-testid='stSidebar']{display:none;}"
           ".block-container{padding-top:@@PT@@ !important;padding-bottom:0 !important;padding-left:2rem !important;padding-right:2rem !important;}</style>")
    return css.replace("@@POS@@", pos).replace("@@FONDO@@", fondo).replace("@@PT@@", "150px" if fijo else "104px")


_IC_CHECK = "<svg width='22' height='22' viewBox='0 0 24 24' fill='none' stroke='#5fd0c5' stroke-width='2.2' stroke-linecap='round' stroke-linejoin='round'><path d='M20 6L9 17l-5-5'/></svg>"
_IC_CAM = "<svg width='22' height='22' viewBox='0 0 24 24' fill='none' stroke='#5fd0c5' stroke-width='2' stroke-linecap='round' stroke-linejoin='round'><path d='M3 8h4l2-3h6l2 3h4v11H3z'/><circle cx='12' cy='13' r='3.5'/></svg>"
_IC_USER = "<svg width='22' height='22' viewBox='0 0 24 24' fill='none' stroke='#5fd0c5' stroke-width='2' stroke-linecap='round' stroke-linejoin='round'><circle cx='12' cy='8' r='4'/><path d='M4 21c0-4.4 3.6-7 8-7s8 2.6 8 7'/></svg>"

ESCENA_SVG = """
<svg viewBox='0 0 520 440' xmlns='http://www.w3.org/2000/svg' role='img' aria-label='Texto y fotografía se combinan para clasificar el incidente'>
  <defs>
    <linearGradient id='halo' x1='0' y1='0' x2='1' y2='1'><stop offset='0' stop-color='#5fd0c5' stop-opacity='.42'/><stop offset='1' stop-color='#13476b' stop-opacity='.05'/></linearGradient>
  </defs>
  <circle cx='260' cy='220' r='196' fill='url(#halo)' opacity='.55'/>
  <circle cx='260' cy='220' r='150' fill='none' stroke='rgba(255,255,255,.22)' stroke-width='1.5' stroke-dasharray='3 9'/>
  <circle cx='260' cy='220' r='196' fill='none' stroke='rgba(255,255,255,.10)' stroke-width='1.5'/>
  <path d='M168 112 L222 176' stroke='#5fd0c5' stroke-width='2' stroke-dasharray='5 6' fill='none'/>
  <path d='M168 330 L222 266' stroke='#5fd0c5' stroke-width='2' stroke-dasharray='5 6' fill='none'/>
  <path d='M300 220 L352 220' stroke='#5fd0c5' stroke-width='2' stroke-dasharray='5 6' fill='none'/>
  <g transform='translate(196,156) scale(1.0)'>
    <rect x='-6' y='-6' width='140' height='140' rx='32' fill='rgba(255,255,255,.08)' stroke='rgba(255,255,255,.28)'/>
    <g transform='translate(12,12) scale(1.82)'>
      <rect width='64' height='64' rx='15' fill='#13476b'/>
      <path d='M17 30a15 15 0 0 1 30 0' stroke='#5fd0c5' stroke-width='5' fill='none' stroke-linecap='round'/>
      <rect x='11' y='28' width='9' height='15' rx='4.5' fill='#5fd0c5'/><rect x='44' y='28' width='9' height='15' rx='4.5' fill='#5fd0c5'/>
      <path d='M48 43q0 9-13 9' stroke='#5fd0c5' stroke-width='4' fill='none' stroke-linecap='round'/><circle cx='33' cy='52' r='3.5' fill='#ffffff'/>
      <path d='M24 33l6 6 11-12' stroke='#ffffff' stroke-width='4.5' fill='none' stroke-linecap='round' stroke-linejoin='round'/>
    </g>
  </g>
  <g transform='translate(24,60)'>
    <rect width='158' height='68' rx='16' fill='rgba(255,255,255,.12)' stroke='rgba(255,255,255,.30)'/>
    <g stroke='#5fd0c5' stroke-width='2.4' stroke-linecap='round'><path d='M20 24h26'/><path d='M20 34h34'/><path d='M20 44h20'/></g>
    <text x='68' y='31' fill='#ffffff' font-size='16' font-weight='600'>Texto</text>
    <text x='68' y='49' fill='#c3d6e4' font-size='12'>Descripción</text>
  </g>
  <g transform='translate(24,312)'>
    <rect width='158' height='68' rx='16' fill='rgba(255,255,255,.12)' stroke='rgba(255,255,255,.30)'/>
    <g fill='none' stroke='#5fd0c5' stroke-width='2.2' stroke-linecap='round' stroke-linejoin='round'><path d='M14 26h8l3-5h12l3 5h8v22H14z'/><circle cx='31' cy='36' r='5.5'/></g>
    <text x='68' y='31' fill='#ffffff' font-size='16' font-weight='600'>Fotografía</text>
    <text x='68' y='49' fill='#c3d6e4' font-size='12'>Evidencia</text>
  </g>
  <g transform='translate(350,186)'>
    <rect width='154' height='68' rx='16' fill='rgba(95,208,197,.20)' stroke='rgba(95,208,197,.55)'/>
    <circle cx='28' cy='34' r='13' fill='#1b6a73'/><path d='M21 34l5 5 9-10' stroke='#fff' stroke-width='3' fill='none' stroke-linecap='round' stroke-linejoin='round'/>
    <text x='52' y='31' fill='#ffffff' font-size='15' font-weight='600'>Área asignada</text>
    <text x='52' y='49' fill='#c3d6e4' font-size='12'>Prioridad</text>
  </g>
</svg>
"""


def _nav(lateral):
    if lateral == "acceso":
        enlaces = "<a href='/' target='_self'>Volver al inicio</a>"
    else:
        enlaces = ("<a href='#como-funciona'>Cómo funciona</a><a href='#categorias'>Incidentes atendidos</a><a href='#roles'>Perfiles</a>"
                   "<a class='tn-btn' href='?vista=login' target='_self'>Iniciar sesión</a>")
    return ("<div class='topnav'><div class='topnav-in'><div class='brand'>%s</div><div class='tn-links'>%s</div></div></div>"
            % (logo_html(40), enlaces))


def vista_inicio():
    st.markdown(_css_hero(), unsafe_allow_html=True)
    if TEMA_NUEVO:
        st.warning("Se creó la configuración visual por primera vez. Detén la aplicación (Ctrl + C en la terminal) y vuelve a ejecutarla para ver los colores definitivos.")
    st.markdown(_nav("inicio"), unsafe_allow_html=True)
    c1, c2 = st.columns([1.15, 1], gap="large")
    with c1:
        st.markdown("""
        <div class='hero-txt'>
          <h1>Cada incidente de TI, en manos del área correcta</h1>
          <p class='lead'>Describe la falla y adjunta una fotografía. El sistema analiza texto e imagen en conjunto y determina el tipo de incidente,
          la prioridad y el área responsable.</p>
          <div class='feat'><div class='ic'>@@CAM@@</div><div><b>Texto y fotografía, juntos</b><span>Cuando la descripción es vaga, la imagen aporta el contexto que falta.</span></div></div>
          <div class='feat'><div class='ic'>@@CHECK@@</div><div><b>Prioridad con explicación</b><span>Cada decisión indica en qué criterios se apoyó.</span></div></div>
          <div class='feat'><div class='ic'>@@USER@@</div><div><b>Una persona revisa lo dudoso</b><span>Si la IA no está segura o texto e imagen se contradicen, el ticket pasa a la mesa de ayuda.</span></div></div>
          <div class='cta-row'><a class='btn-p' href='?vista=login' target='_self'>Iniciar sesión</a><a class='btn-g' href='?vista=registro' target='_self'>Crear cuenta</a></div>
        </div>""".replace("@@CAM@@", _IC_CAM).replace("@@CHECK@@", _IC_CHECK).replace("@@USER@@", _IC_USER), unsafe_allow_html=True)
    with c2:
        st.markdown("<div class='escena'>%s</div>" % ESCENA_SVG, unsafe_allow_html=True)

    cats = "".join("<span class='cat'>%s</span>" % TIPO_ES[t] for t in TIPOS)
    html = """
    <div class='seccion' id='como-funciona' style='margin-top:96px'>
      <h2>Cómo funciona</h2><p class='sub'>Tres pasos, sin formularios largos.</p>
      <div class='grid3'>
        <div class='paso'><div class='n'>1</div><h4>Describe el problema</h4><p>Escribe qué ocurre con tus propias palabras, en español o en inglés.</p></div>
        <div class='paso'><div class='n'>2</div><h4>Adjunta una fotografía</h4><p>Si el texto es vago, la imagen aporta el contexto: el equipo, el error en pantalla o el daño visible.</p></div>
        <div class='paso'><div class='n'>3</div><h4>Recibe la clasificación</h4><p>El ticket llega al área responsable con su prioridad. Si hay dudas, lo revisa la mesa de ayuda antes de asignarlo.</p></div>
      </div>
    </div>
    <div class='seccion' id='categorias'>
      <h2>Incidentes que atiende</h2><p class='sub'>Once categorías de soporte e infraestructura de TI.</p>
      @@CATS@@
    </div>
    <div class='seccion' id='roles'>
      <h2>Un portal para cada perfil</h2><p class='sub'>Cada persona ve solo lo que necesita.</p>
      <div class='grid2'>
        <div class='paso'><h4>Colaboradores</h4><ul><li>Registran incidentes con texto y fotografía</li><li>Reciben el área asignada y la prioridad</li><li>Siguen el estado de cada ticket</li></ul></div>
        <div class='paso'><h4>Mesa de ayuda y administración</h4><ul><li>Panel con indicadores y gráficos</li><li>Bandeja con filtros y revisión de casos dudosos</li><li>Control de la confianza mínima de la IA y de los usuarios</li></ul></div>
      </div>
    </div>
    <div class='footer'>
      <div class='footer-in'>
        <div><div class='brand'>@@LOGO@@</div><p style='margin-top:12px;max-width:26em'>Clasificación multimodal de incidentes de mesa de ayuda: texto e imagen para asignar cada caso al área correcta.</p></div>
        <div><h5>Explorar</h5><a href='#como-funciona'>Cómo funciona</a><a href='#categorias'>Incidentes atendidos</a><a href='#roles'>Perfiles</a><a href='?vista=login' target='_self'>Iniciar sesión</a></div>
        <div><h5>Contacto</h5><p>@@MAIL@@</p><p>@@FONO@@</p><p>@@HORA@@</p></div>
      </div>
      <div class='copy'>&copy; 2026 @@EMPRESA@@. Prototipo académico.</div>
    </div>
    """
    html = (html.replace("@@CATS@@", cats).replace("@@LOGO@@", logo_html(38)).replace("@@MAIL@@", CONTACTO_CORREO)
            .replace("@@FONO@@", CONTACTO_FONO).replace("@@HORA@@", CONTACTO_HORARIO).replace("@@EMPRESA@@", EMPRESA))
    st.markdown(html, unsafe_allow_html=True)


def vista_acceso(modo):
    st.markdown(_css_hero(fijo=True), unsafe_allow_html=True)
    st.markdown(_nav("acceso"), unsafe_allow_html=True)
    _, centro, _ = st.columns([1, 1.05, 1])
    with centro:
        with st.container(border=True, key="loginbox"):
            st.markdown("<div class='acc-logo'>%s</div><h3 class='acc-tit'>%s</h3><p class='acc-sub'>%s</p>" % (
                marca_html(64), "Bienvenido de vuelta" if modo == "login" else "Crea tu cuenta",
                "Ingresa con tu cuenta corporativa para continuar." if modo == "login" else "Regístrate como colaborador para reportar incidentes."),
                unsafe_allow_html=True)
            if modo == "login":
                with st.form("form_login", border=False):
                    usuario = st.text_input("Usuario", key="login_user")
                    clave = st.text_input("Contraseña", type="password", key="login_pass")
                    ok = st.form_submit_button("Ingresar", type="primary", width="stretch")
                if ok:
                    df = consulta("SELECT * FROM usuarios WHERE usuario=?", (usuario.strip().lower(),))
                    if not df.empty and secrets.compare_digest(df.iloc[0]["clave"], hash_clave(clave, df.iloc[0]["sal"])):
                        st.session_state["user"] = {"usuario": df.iloc[0]["usuario"], "nombre": df.iloc[0]["nombre"], "rol": df.iloc[0]["rol"],
                                                    "area": "" if vacio(df.iloc[0]["area"]) else df.iloc[0]["area"]}
                        st.query_params.clear()
                        st.rerun()
                    else:
                        st.error("Usuario o contraseña incorrectos.")
                st.markdown("<p class='acc-alt'>¿No tienes cuenta? <a href='?vista=registro' target='_self'>Regístrate</a></p>", unsafe_allow_html=True)
            else:
                with st.form("form_registro", border=False):
                    n_usuario = st.text_input("Usuario", key="reg_user")
                    n_nombre = st.text_input("Nombre completo", key="reg_nombre")
                    n_clave = st.text_input("Contraseña (mínimo 6 caracteres)", type="password", key="reg_pass")
                    n_clave2 = st.text_input("Repite la contraseña", type="password", key="reg_pass2")
                    ok2 = st.form_submit_button("Crear cuenta", type="primary", width="stretch")
                if ok2:
                    if not n_usuario.strip() or not n_nombre.strip():
                        st.error("Completa usuario y nombre.")
                    elif len(n_clave) < 6:
                        st.error("La contraseña debe tener al menos 6 caracteres.")
                    elif n_clave != n_clave2:
                        st.error("Las contraseñas no coinciden.")
                    else:
                        try:
                            crear_usuario(n_usuario, n_nombre, n_clave, "Colaborador")
                            st.success("Cuenta creada. Ya puedes iniciar sesión.")
                        except sqlite3.IntegrityError:
                            st.error("Ese usuario ya existe.")
                st.markdown("<p class='acc-alt'>¿Ya tienes cuenta? <a href='?vista=login' target='_self'>Inicia sesión</a></p>", unsafe_allow_html=True)


def portada():
    vista = st.query_params.get("vista", "")
    if vista in ("login", "registro"):
        vista_acceso("login" if vista == "login" else "registro")
    else:
        vista_inicio()


# ============================================================================= PAGINAS (COLABORADOR Y ADMIN)
def pagina_nuevo(u, tecnico):
    titulo("Nuevo ticket")
    cfg = cfg_get()
    c1, c2 = st.columns([1, 1.2], gap="large")
    with c1:
        with st.form("form_ticket", clear_on_submit=True):
            texto = st.text_area("¿Qué está pasando?", height=150, key="t_texto",
                                 placeholder="Describe la falla con tus palabras (español o inglés). Ejemplo: mi laptop se apaga sola y se pone lenta.")
            archivo = st.file_uploader("Adjuntar una fotografía (opcional)", type=EXT_IMG, key="t_foto")
            enviar = st.form_submit_button("Enviar ticket", type="primary", width="stretch")
        if enviar:
            if not texto.strip():
                st.error("Escribe una descripción del problema.")
            else:
                sis = cargar_sistema(CARPETA)
                imagen = Image.open(archivo) if archivo is not None else None
                with st.spinner("Analizando texto e imagen..."):
                    r = sis.predecir(texto, imagen, cfg["tau_texto"], cfg["tau_imagen"], cfg["tau_auto"])
                st.session_state["ultimo"] = registrar_ticket(u["usuario"], texto, imagen, r)
    with c2:
        if "ultimo" in st.session_state:
            mostrar_ticket(st.session_state["ultimo"], tecnico=tecnico)
        else:
            st.info("Aquí verás el resultado en cuanto envíes tu ticket.")


def pagina_mis_tickets(u):
    titulo("Mis tickets")
    df = cargar_tickets("WHERE usuario=?", (u["usuario"],))
    if df.empty:
        st.info("Todavía no has enviado tickets.")
        return
    st.dataframe(tabla_vista(df).drop(columns=["Usuario", "Confianza", "SLA"]), hide_index=True, width="stretch")
    sel = st.selectbox("Ver detalle", df["id"].tolist(), format_func=lambda i: "TK-%05d · %s" % (i, df.loc[df["id"] == i, "texto"].iloc[0][:60]))
    mostrar_ticket(sel, tecnico=False)


def pagina_panel():
    titulo("Panel general")
    df = cargar_tickets()
    if df.empty:
        st.info("Aún no hay tickets. Crea uno desde «Nuevo ticket» o con «Carga masiva».")
        return
    pend = int((df["estado"] == "Pendiente de revisión").sum())
    k = st.columns(5)
    datos = [("Tickets totales", len(df)), ("Asignados por la IA", "%.0f %%" % (df["auto"].mean() * 100)),
             ("Pendientes de revisión", pend), ("Prioridad alta", int((df["prioridad_v"] == "Alta").sum())),
             ("Confianza media", "%.0f %%" % (df["conf"].mean() * 100))]
    for col, (et, val) in zip(k, datos):
        col.markdown(kpi(et, val), unsafe_allow_html=True)
    st.write("")
    res = df[df["estado"] == "Resuelto"]
    abiertos = df[df["estado"].isin(ABIERTOS)]
    cumplidos = int((res["sla"] == "Cumplido").sum())
    horas = [(dt.datetime.strptime(r, FMT) - dt.datetime.strptime(c, FMT)).total_seconds() / 3600 for r, c in zip(res["resuelto"], res["creado"]) if not vacio(r)]
    k2 = st.columns(5)
    datos2 = [("Resueltos", len(res)), ("En atención", int((df["estado"] == "En atención").sum())),
              ("Sin responsable", int((abiertos["asignado_a"].map(vacio)).sum())), ("Fuera de plazo (vencidos)", int((df["sla"] == "Vencido").sum())),
              ("Cumplimiento del plazo", ("%.0f %%" % (100 * cumplidos / len(res))) if len(res) else "—")]
    for col, (et, val) in zip(k2, datos2):
        col.markdown(kpi(et, val), unsafe_allow_html=True)
    st.write("")
    if int((df["sla"] == "Vencido").sum()):
        st.error("Hay %d ticket(s) con el plazo de atención vencido." % int((df["sla"] == "Vencido").sum()))
    if pend:
        st.warning("Hay %d ticket(s) esperando revisión humana. Ve a «Revisión humana»." % pend)
    g1, g2 = st.columns(2)
    with g1:
        st.markdown("##### Tickets por tipo")
        barras(df["tipo_v"].map(tes).value_counts().sort_values(), horizontal=True)
        st.markdown("##### Tickets por prioridad")
        barras(df["prioridad_v"].value_counts().reindex(PRIORIDADES).fillna(0), horizontal=True)
    with g2:
        st.markdown("##### Tickets por área responsable")
        barras(df["area_v"].value_counts().sort_values(), horizontal=True)
        st.markdown("##### Tickets por día")
        barras(df["creado"].str[:10].value_counts().sort_index())
    st.markdown("##### Carga abierta por técnico")
    if abiertos.empty:
        st.caption("No hay tickets abiertos.")
    else:
        barras(abiertos["atiende"].value_counts().sort_values(), horizontal=True)
    st.markdown("##### Últimos tickets")
    st.dataframe(tabla_vista(df.head(10)), hide_index=True, width="stretch")


def pagina_bandeja():
    titulo("Bandeja de tickets")
    flash()
    df = cargar_tickets()
    if df.empty:
        st.info("Aún no hay tickets.")
        return
    f = st.columns(5)
    sel_e = f[0].multiselect("Estado", ESTADOS, default=ESTADOS)
    sel_p = f[1].multiselect("Prioridad", PRIORIDADES, default=PRIORIDADES)
    sel_a = f[2].multiselect("Área", sorted(df["area_v"].unique()), default=sorted(df["area_v"].unique()))
    sel_t = f[3].multiselect("Tipo", sorted(df["tipo_v"].unique()), default=sorted(df["tipo_v"].unique()), format_func=tes)
    busca = f[4].text_input("Buscar en el texto")
    vista = df[df["estado"].isin(sel_e) & df["prioridad_v"].isin(sel_p) & df["area_v"].isin(sel_a) & df["tipo_v"].isin(sel_t)]
    if busca.strip():
        vista = vista[vista["texto"].str.contains(busca.strip(), case=False, na=False)]
    st.caption("Mostrando %d de %d tickets" % (len(vista), len(df)))
    st.dataframe(tabla_vista(vista), hide_index=True, width="stretch")
    st.download_button("Descargar lo filtrado (CSV)", tabla_vista(vista).to_csv(index=False).encode("utf-8"), "tickets.csv", "text/csv")
    if vista.empty:
        return
    st.markdown("---")
    sel = st.selectbox("Abrir ticket", vista["id"].tolist(), format_func=lambda i: "TK-%05d · %s" % (i, df.loc[df["id"] == i, "texto"].iloc[0][:60]))
    mostrar_ticket(sel, tecnico=True)
    fila = df[df["id"] == sel].iloc[0]
    actual = fila["estado"]
    if actual == "Pendiente de revisión":
        st.info("Este ticket espera revisión humana. Resuélvelo en «Revisión humana».")
        return
    st.markdown("---")
    st.markdown("#### Gestión del ticket")
    c1, c2 = st.columns(2, gap="large")
    with c1:
        estados_ok = [e for e in ESTADOS if e != "Pendiente de revisión"]
        nuevo = st.selectbox("Cambiar estado", estados_ok, index=estados_ok.index(actual) if actual in estados_ok else 0, key="est_%d" % sel)
        if st.button("Actualizar estado", key="btn_est_%d" % sel):
            t_ = ahora()
            ejecutar("UPDATE tickets SET estado=?, actualizado=?, resuelto=? WHERE id=?", (nuevo, t_, t_ if nuevo == "Resuelto" else "", int(sel)))
            evento(sel, st.session_state["user"]["usuario"], "Estado cambiado a %s" % nuevo)
            st.session_state["flash"] = "Estado actualizado."
            st.rerun()
    with c2:
        tecs = consulta("SELECT usuario, nombre, area FROM usuarios WHERE rol='Técnico' ORDER BY (area=?) DESC, nombre", (fila["area_v"],))
        if tecs.empty:
            st.caption("No hay técnicos registrados. Créalos en «Usuarios».")
        else:
            opciones = tecs["usuario"].tolist()
            act = fila["asignado_a"] if fila["asignado_a"] in opciones else opciones[0]
            nuevo_t = st.selectbox("Reasignar a", opciones, index=opciones.index(act), key="rea_%d" % sel,
                                   format_func=lambda x: "%s (%s)" % (tecs.loc[tecs["usuario"] == x, "nombre"].iloc[0], tecs.loc[tecs["usuario"] == x, "area"].iloc[0]))
            if st.button("Reasignar", key="btn_rea_%d" % sel):
                ejecutar("UPDATE tickets SET asignado_a=?, actualizado=? WHERE id=?", (nuevo_t, ahora(), int(sel)))
                evento(sel, st.session_state["user"]["usuario"], "Reasignado", "Ahora lo atiende %s" % tecs.loc[tecs["usuario"] == nuevo_t, "nombre"].iloc[0])
                st.session_state["flash"] = "Ticket reasignado."
                st.rerun()


def pagina_revision(u):
    titulo("Revisión humana")
    st.caption("Tickets que la IA no pudo asignar sola: confianza baja o texto e imagen que se contradicen. Tú decides.")
    flash()
    df = cargar_tickets("WHERE estado='Pendiente de revisión'")
    if df.empty:
        st.success("No hay tickets pendientes de revisión.")
        return
    sel = st.selectbox("Ticket pendiente (%d)" % len(df), df["id"].tolist(),
                       format_func=lambda i: "TK-%05d · %s" % (i, df.loc[df["id"] == i, "texto"].iloc[0][:60]))
    mostrar_ticket(sel, tecnico=True)
    t = df[df["id"] == sel].iloc[0]
    st.markdown("---")
    st.markdown("#### Decisión de la mesa de ayuda")
    areas = AREAS if t["area_v"] in AREAS else AREAS + [t["area_v"]]
    with st.form("rev_%d" % sel):
        c1, c2, c3 = st.columns(3)
        tipo_f = c1.selectbox("Tipo de incidente", TIPOS, index=TIPOS.index(t["tipo_v"]) if t["tipo_v"] in TIPOS else 0, format_func=tes)
        prio_f = c2.selectbox("Prioridad", PRIORIDADES, index=PRIORIDADES.index(t["prioridad_v"]) if t["prioridad_v"] in PRIORIDADES else 1)
        area_f = c3.selectbox("Área responsable", areas, index=areas.index(t["area_v"]))
        nota = st.text_area("Nota de la revisión (opcional)")
        ok = st.form_submit_button("Confirmar y asignar", type="primary")
    if ok:
        ejecutar("UPDATE tickets SET tipo_final=?, prioridad_final=?, area_final=?, nota=?, revisado_por=?, estado='Revisado y asignado', actualizado=?, vence=? WHERE id=?",
                 (tipo_f, prio_f, area_f, nota.strip(), u["usuario"], ahora(), calcular_vence(t["creado"], prio_f), int(sel)))
        evento(sel, u["usuario"], "Revisión humana: %s · prioridad %s" % (tes(tipo_f), prio_f), nota.strip())
        tec = derivar(sel, area_f, u["usuario"])
        st.session_state["flash"] = "TK-%05d derivado a %s%s." % (sel, area_f, (" (atiende %s)" % nombres_usuarios().get(tec, tec)) if tec else "")
        st.rerun()


def pagina_lote(u):
    titulo("Carga masiva (CSV)")
    st.write("Sube un CSV con la columna **texto** (opcional: columna **imagen** con el nombre del archivo y sube las imágenes abajo). "
             "Cada fila se registra como un ticket.")
    plantilla = pd.DataFrame({"texto": ["laptop no enciende, urgente", "necesito acceso al sistema de rrhh"], "imagen": ["", ""]})
    st.download_button("Descargar plantilla CSV", plantilla.to_csv(index=False).encode("utf-8"), "plantilla_tickets.csv", "text/csv")
    csv = st.file_uploader("CSV de tickets", type=["csv"], key="csv")
    imgs = st.file_uploader("Imágenes (opcional)", type=EXT_IMG, accept_multiple_files=True, key="imgs")
    if csv is not None and st.button("Procesar lote", type="primary"):
        df = pd.read_csv(csv)
        if "texto" not in df.columns:
            st.error("El CSV debe tener una columna llamada 'texto'.")
            return
        cfg, sis = cfg_get(), cargar_sistema(CARPETA)
        mapa = {f.name: f for f in imgs}
        barra = st.progress(0.0, text="Procesando...")
        for k, row in df.iterrows():
            nombre = str(row.get("imagen", "") or "")
            im = Image.open(mapa[nombre]) if nombre in mapa else None
            r = sis.predecir(str(row["texto"]), im, cfg["tau_texto"], cfg["tau_imagen"], cfg["tau_auto"])
            registrar_ticket(u["usuario"], str(row["texto"]), im, r)
            barra.progress((k + 1) / len(df), text="Procesando %d/%d" % (k + 1, len(df)))
        st.success("Se registraron %d tickets. Míralos en la bandeja." % len(df))


def pagina_config():
    titulo("Configuración de la IA")
    st.write("Aquí decides **qué tan segura debe estar la IA** para actuar sola. Los colaboradores no ven ni modifican esto.")
    flash()
    cfg = cfg_get()
    sugerido = None
    p = os.path.join(CARPETA, "config.json")
    if os.path.exists(p):
        sugerido = json.load(open(p, encoding="utf-8")).get("tau_auto")
    c1, c2 = st.columns([1.1, 1], gap="large")
    with c1:
        tau_auto = st.slider("Confianza mínima para asignar sin revisión (τ_auto)", 0.30, 0.99, min(max(cfg["tau_auto"], 0.30), 0.99), 0.01)
        st.caption("Más alto = la IA decide solo en menos casos, pero se equivoca menos. Más bajo = más automático, más riesgo." +
                   ("  Valor sugerido por la validación del notebook: **%.2f**." % sugerido if sugerido else ""))
        tau_texto = st.slider("Confianza mínima del texto (τ_texto)", 0.10, 0.99, min(max(cfg["tau_texto"], 0.10), 0.99), 0.01)
        st.caption("Si el texto queda por debajo, se considera ambiguo y el sistema se apoya en la foto.")
        tau_img = st.slider("Confianza mínima de la imagen (τ_imagen)", 0.10, 0.99, min(max(cfg["tau_imagen"], 0.10), 0.99), 0.01)
        st.caption("Si la imagen queda por debajo (por ejemplo una foto que no es de un equipo), se ignora.")
        if st.button("Guardar configuración", type="primary"):
            cfg_set({"tau_auto": tau_auto, "tau_texto": tau_texto, "tau_imagen": tau_img})
            st.session_state["flash"] = "Configuración guardada. Se aplica a los próximos tickets."
            st.rerun()
    with c2:
        st.markdown("##### Simulación con tus tickets")
        df = consulta("SELECT conf, ruta FROM tickets")
        if df.empty:
            st.info("Cuando existan tickets verás aquí cuántos pasarían solos con el umbral elegido.")
        else:
            ok = ((df["conf"] >= tau_auto) & (~df["ruta"].str.contains("conflicto"))).mean()
            st.metric("Tickets que se asignarían solos", "%.0f %%" % (ok * 100))
            st.metric("Tickets que irían a revisión humana", "%.0f %%" % ((1 - ok) * 100))
            st.caption("Calculado sobre los %d tickets registrados." % len(df))
    st.markdown("---")
    st.markdown("##### Plazos de atención (SLA)")
    st.caption("Tiempo máximo para atender un ticket según su prioridad (que resulta del impacto y la urgencia). Son valores de referencia editables; "
               "deben acordarse con el área usuaria.")
    s1, s2, s3 = st.columns(3)
    h_alta = s1.number_input("Prioridad alta (horas)", 1.0, 720.0, float(cfg["sla_alta"]), 1.0, key="sla_a")
    h_media = s2.number_input("Prioridad media (horas)", 1.0, 720.0, float(cfg["sla_media"]), 1.0, key="sla_m")
    h_baja = s3.number_input("Prioridad baja (horas)", 1.0, 720.0, float(cfg["sla_baja"]), 1.0, key="sla_b")
    if st.button("Guardar plazos", key="guardar_sla"):
        cfg_set({"sla_alta": h_alta, "sla_media": h_media, "sla_baja": h_baja})
        st.session_state["flash"] = "Plazos guardados. Se aplican a los tickets nuevos."
        st.rerun()


def pagina_evidencia():
    titulo("Evidencia del modelo")
    st.caption("Resultados experimentales generados por el notebook (conjunto de prueba, nunca usado para entrenar).")
    ruta_res = os.path.join("resultados", "resultados.json")
    if not os.path.exists(ruta_res):
        st.warning("No se encontró resultados/resultados.json (descomprime artefactos_y_resultados.zip junto a la app).")
    else:
        R = json.load(open(ruta_res, encoding="utf-8"))
        titulos = [("dataset", "Dataset"), ("baseline_5_algoritmos", "Texto: 5 algoritmos clásicos (baseline)"), ("texto", "Texto: baseline vs DistilBERT"),
                   ("imagen_scratch_vs_TL", "Imagen: CNN desde cero vs Transfer Learning"), ("fusion", "Fusión multimodal: 5 enfoques"),
                   ("area", "Área responsable"), ("robustez", "Robustez: sin imagen / sin texto"), ("conflicto", "Conflicto texto vs imagen"),
                   ("umbral", "Umbral de confianza elegido"), ("costos", "Costo-beneficio (supuestos)")]
        for clave, tit in titulos:
            if clave not in R:
                continue
            v = R[clave]
            st.markdown("**%s**" % tit)
            try:
                if isinstance(v, list):
                    st.dataframe(pd.DataFrame(v), hide_index=True)
                elif isinstance(v, dict) and v and all(isinstance(x, dict) for x in v.values()):
                    st.dataframe(pd.DataFrame(v).T)
                elif isinstance(v, dict):
                    st.dataframe(pd.DataFrame({"valor": {k: (json.dumps(x, ensure_ascii=False) if isinstance(x, (dict, list)) else x) for k, x in v.items()}}).astype(str))
            except Exception:
                st.json(v)
        if "prioridad" in R:
            st.markdown("**Prioridad (modelo aprendido vs reglas)**")
            st.dataframe(pd.DataFrame(R["prioridad"].get("tabla", [])), hide_index=True)
            st.caption("AUC-ROC por clase: " + ", ".join("%s = %.3f" % (k, x) for k, x in R["prioridad"].get("auc_roc_por_clase", {}).items()))
        figuras = [("fig_eda.png", "Exploración del dataset"), ("fig_cm_baseline.png", "Matriz de confusión: baseline"), ("fig_cm_distilbert.png", "Matriz de confusión: DistilBERT (solo texto)"),
                   ("fig_cm_resnet.png", "Matriz de confusión: ResNet-50 (solo imagen)"), ("fig_fusion.png", "Fusión por tipo de texto"),
                   ("fig_cm_fusion.png", "Matriz de confusión: modelo final (atención cruzada)"), ("fig_roc_prioridad.png", "Curvas ROC de prioridad"),
                   ("fig_cobertura_exactitud.png", "Cobertura vs exactitud")]
        for f, t in figuras:
            pth = os.path.join("resultados", f)
            if os.path.exists(pth):
                st.image(pth, caption=t)
    with st.expander("Alcance y límites del prototipo", expanded=False):
        st.markdown("""
- **Dominio:** incidentes de soporte de TI corporativo (mesa de ayuda), 11 categorías incluyendo infraestructura (climatización, energía, servidores).
- **Datos:** dataset multimodal propio. Los **textos son sintéticos** (plantillas en español e inglés); las **imágenes** provienen de Wikimedia Commons (licencia libre), imágenes generadas con IA y capturas de pantalla dibujadas por código. Ver `ficha_dataset.json` y `atribuciones.csv`.
- **Prioridad:** modelo aprendido sobre etiquetas de una matriz impacto × urgencia (estilo ITIL). Las métricas sobre datos sintéticos son optimistas; se recomienda validar con tickets reales.
- **Área responsable:** regla por categoría.
- **Imágenes fuera de dominio:** se detectan por baja confianza y por la categoría «Otros / fuera de alcance».
- **Uso responsable:** el sistema **apoya** el triaje; los casos de conflicto o baja confianza pasan a una persona.
""")


def pagina_usuarios():
    titulo("Usuarios")
    flash()
    df = consulta("SELECT usuario AS Usuario, nombre AS Nombre, rol AS Rol, area AS \"Área\", creado AS Creado FROM usuarios ORDER BY id")
    st.dataframe(df, hide_index=True, width="stretch")
    st.markdown("#### Crear usuario")
    with st.form("form_usuario", clear_on_submit=True):
        c1, c2 = st.columns(2)
        usuario = c1.text_input("Usuario", key="u_user")
        nombre = c2.text_input("Nombre completo", key="u_nombre")
        c3, c4 = st.columns(2)
        clave = c3.text_input("Contraseña (mínimo 6 caracteres)", type="password", key="u_pass")
        rol = c4.selectbox("Rol", ROLES, key="u_rol")
        area = st.selectbox("Área (obligatoria solo para técnicos)", ["—"] + AREAS, key="u_area")
        ok = st.form_submit_button("Crear usuario", type="primary")
    if ok:
        if not usuario.strip() or not nombre.strip() or len(clave) < 6:
            st.error("Completa todos los campos (contraseña de al menos 6 caracteres).")
        elif rol == "Técnico" and area == "—":
            st.error("Un técnico debe pertenecer a un área.")
        else:
            try:
                crear_usuario(usuario, nombre, clave, rol, area if rol == "Técnico" else "")
                st.session_state["flash"] = "Usuario creado."
                st.rerun()
            except sqlite3.IntegrityError:
                st.error("Ese usuario ya existe.")


def pagina_equipos():
    titulo("Equipos y responsables")
    flash()
    st.write("Cada ticket se deriva automáticamente al **técnico del área con menos tickets abiertos**. Los técnicos se crean en «Usuarios» (rol Técnico y área).")
    df = cargar_tickets()
    tec = consulta("SELECT usuario, nombre, area FROM usuarios WHERE rol='Técnico' ORDER BY area, nombre")
    filas = []
    for ar in AREAS:
        equipo = tec[tec["area"] == ar]
        d = df[df["area_v"] == ar] if not df.empty else df
        filas.append({"Área": ar, "Responsables": ", ".join(equipo["nombre"]) if not equipo.empty else "Sin técnicos",
                      "Abiertos": int(d["estado"].isin(ABIERTOS).sum()) if not df.empty else 0,
                      "En atención": int((d["estado"] == "En atención").sum()) if not df.empty else 0,
                      "Vencidos": int((d["sla"] == "Vencido").sum()) if not df.empty else 0,
                      "Resueltos": int((d["estado"] == "Resuelto").sum()) if not df.empty else 0})
    st.dataframe(pd.DataFrame(filas), hide_index=True, width="stretch")
    if not df.empty:
        sin = df[df["estado"].isin(ABIERTOS) & df["asignado_a"].map(vacio)]
        st.markdown("##### Tickets abiertos sin responsable")
        if sin.empty:
            st.success("Todos los tickets abiertos tienen un técnico asignado.")
        else:
            st.dataframe(tabla_vista(sin)[["Código", "Descripción", "Prioridad", "Área", "Plazo"]], hide_index=True, width="stretch")


def _tabla_tecnico(df):
    return tabla_vista(df)[["Código", "Descripción", "Prioridad", "Estado", "Atiende", "Plazo", "SLA"]]


def pagina_asignaciones(u):
    titulo("Mis asignaciones")
    flash()
    todos = cargar_tickets("WHERE asignado_a=?", (u["usuario"],))
    df = todos[todos["estado"].isin(ABIERTOS)].sort_values(["vence", "id"]) if not todos.empty else todos
    k = st.columns(4)
    datos = [("Abiertos", len(df)), ("En atención", int((df["estado"] == "En atención").sum()) if not df.empty else 0),
             ("Vencidos", int((df["sla"] == "Vencido").sum()) if not df.empty else 0), ("Resueltos por ti", int((todos["estado"] == "Resuelto").sum()) if not todos.empty else 0)]
    for col, (et, val) in zip(k, datos):
        col.markdown(kpi(et, val), unsafe_allow_html=True)
    st.write("")
    if df.empty:
        st.success("No tienes tickets pendientes de atención.")
        return
    st.dataframe(_tabla_tecnico(df), hide_index=True, width="stretch")
    sel = st.selectbox("Abrir ticket", df["id"].tolist(), format_func=lambda i: "TK-%05d · %s" % (i, df.loc[df["id"] == i, "texto"].iloc[0][:60]))
    mostrar_ticket(sel, tecnico=True)
    actual = df.loc[df["id"] == sel, "estado"].iloc[0]
    st.markdown("---")
    st.markdown("#### Atención del ticket")
    if actual != "En atención":
        if st.button("Tomar en atención", type="primary", key="tomar_%d" % sel):
            ejecutar("UPDATE tickets SET estado='En atención', actualizado=? WHERE id=?", (ahora(), int(sel)))
            evento(sel, u["usuario"], "Tomado en atención")
            st.session_state["flash"] = "TK-%05d está ahora en atención." % sel
            st.rerun()
    nota = st.text_area("Qué se hizo para resolverlo", key="nota_res_%d" % sel)
    if st.button("Marcar como resuelto", key="resolver_%d" % sel):
        if not nota.strip():
            st.error("Describe brevemente la solución antes de cerrar el ticket.")
        else:
            t_ = ahora()
            ejecutar("UPDATE tickets SET estado='Resuelto', resuelto=?, solucion=?, actualizado=? WHERE id=?", (t_, nota.strip(), t_, int(sel)))
            evento(sel, u["usuario"], "Ticket resuelto", nota.strip())
            st.session_state["flash"] = "TK-%05d resuelto. Gracias." % sel
            st.rerun()


def pagina_cola(u):
    titulo("Cola de mi área")
    flash()
    df = cargar_tickets()
    area = u.get("area", "")
    st.caption("Área: %s" % (area or "sin área asignada"))
    if df.empty or not area:
        st.info("No hay tickets en tu área.")
        return
    df = df[df["estado"].isin(ABIERTOS) & (df["area_v"] == area)].sort_values(["vence", "id"])
    if df.empty:
        st.success("No hay tickets abiertos en tu área.")
        return
    st.dataframe(_tabla_tecnico(df), hide_index=True, width="stretch")
    sel = st.selectbox("Abrir ticket", df["id"].tolist(), format_func=lambda i: "TK-%05d · %s" % (i, df.loc[df["id"] == i, "texto"].iloc[0][:60]))
    mostrar_ticket(sel, tecnico=True)
    fila = df[df["id"] == sel].iloc[0]
    if vacio(fila["asignado_a"]):
        if st.button("Tomar este ticket", type="primary", key="cola_tomar_%d" % sel):
            ejecutar("UPDATE tickets SET asignado_a=?, estado='En atención', actualizado=? WHERE id=?", (u["usuario"], ahora(), int(sel)))
            evento(sel, u["usuario"], "Tomado desde la cola del área")
            st.session_state["flash"] = "TK-%05d es tuyo." % sel
            st.rerun()
    else:
        st.info("Lo atiende %s." % fila["atiende"])


# ============================================================================= APLICACION
def app_principal():
    u = st.session_state["user"]
    es_admin = u["rol"] == "Administrador"
    es_tec = u["rol"] == "Técnico"
    if es_admin:
        paginas = ["Panel general", "Bandeja de tickets", "Revisión humana", "Equipos y responsables", "Nuevo ticket", "Carga masiva",
                   "Configuración de IA", "Evidencia del modelo", "Usuarios"]
    elif es_tec:
        paginas = ["Mis asignaciones", "Cola de mi área"]
    else:
        paginas = ["Nuevo ticket", "Mis tickets"]
    with st.sidebar:
        st.markdown(logo_html(38) + "<div class='sb-rol'>%s</div>" % ("Panel de administración" if es_admin else ("Portal del técnico" if es_tec else "Portal del colaborador")), unsafe_allow_html=True)
        iniciales = "".join(p[0] for p in u["nombre"].split()[:2]).upper() or "U"
        sub_rol = u["rol"] + (" &middot; " + u["area"] if es_tec and u.get("area") else " &middot; " + u["usuario"])
        st.markdown("<div class='sb-user'><div class='av'>%s</div><div><div class='hola'>Bienvenido, %s</div><div class='rol'>%s</div></div></div>"
                    % (iniciales, u["nombre"].split()[0], sub_rol), unsafe_allow_html=True)
        pagina = st.radio("Menú", paginas, label_visibility="collapsed", key="pagina")
        if es_admin:
            n = int(consulta("SELECT COUNT(*) AS n FROM tickets WHERE estado='Pendiente de revisión'").iloc[0, 0])
            st.markdown("<div class='sb-badge'><span>Pendientes de revisión</span><b>%d</b></div>" % n, unsafe_allow_html=True)
        if es_tec:
            n = int(consulta("SELECT COUNT(*) AS n FROM tickets WHERE asignado_a=? AND estado IN (?,?,?)", (u["usuario"],) + ABIERTOS).iloc[0, 0])
            st.markdown("<div class='sb-badge'><span>Tickets abiertos a tu cargo</span><b>%d</b></div>" % n, unsafe_allow_html=True)
        st.divider()
        if st.button("Cerrar sesión", width="stretch", key="logout"):
            for k in list(st.session_state.keys()):
                del st.session_state[k]
            st.rerun()

    if not os.path.exists(os.path.join(CARPETA, "config.json")):
        st.error("No se encontró la carpeta **artefactos/**. Ejecuta primero el notebook y descomprime `artefactos_y_resultados.zip` junto a este archivo.")
        st.stop()

    if pagina == "Nuevo ticket":
        pagina_nuevo(u, tecnico=es_admin)
    elif pagina == "Mis tickets":
        pagina_mis_tickets(u)
    elif pagina == "Panel general":
        pagina_panel()
    elif pagina == "Bandeja de tickets":
        pagina_bandeja()
    elif pagina == "Revisión humana":
        pagina_revision(u)
    elif pagina == "Carga masiva":
        pagina_lote(u)
    elif pagina == "Configuración de IA":
        pagina_config()
    elif pagina == "Evidencia del modelo":
        pagina_evidencia()
    elif pagina == "Usuarios":
        pagina_usuarios()
    elif pagina == "Equipos y responsables":
        pagina_equipos()
    elif pagina == "Mis asignaciones":
        pagina_asignaciones(u)
    elif pagina == "Cola de mi área":
        pagina_cola(u)


init_db()
if "user" not in st.session_state:
    portada()
else:
    app_principal()
