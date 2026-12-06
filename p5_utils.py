"""
p5_utils.py (v2) - Utilidades SIN PyTorch. Proyecto 5: mesa de ayuda TI multimodal (11 categorias).
"""
import re
import json
import numpy as np

SEED = 42

# ----------------------------------------------------------------------------
# 1. LIMPIEZA DE TEXTO (la MISMA funcion se usa en entrenamiento y en la app)
# ----------------------------------------------------------------------------
_URL = re.compile(r"https?://\S+|www\.\S+")
_MAIL = re.compile(r"\S+@\S+")
_NO_ALNUM = re.compile(r"[^a-z0-9\u00e1\u00e9\u00ed\u00f3\u00fa\u00fc\u00f1\s]")
_SPACES = re.compile(r"\s+")


def limpiar_texto(t) -> str:
    """Minusculas, sin URLs/correos/puntuacion, espacios normalizados. Conserva tildes y n con tilde."""
    if not isinstance(t, str):
        return ""
    t = t.lower()
    t = _URL.sub(" ", t)
    t = _MAIL.sub(" ", t)
    t = _NO_ALNUM.sub(" ", t)
    return _SPACES.sub(" ", t).strip()


# ----------------------------------------------------------------------------
# 2. CATEGORIAS, AREAS Y REGLAS (transparentes, auditables)
# ----------------------------------------------------------------------------
CATEGORIAS = ["equipo_computo", "pantalla_monitor", "perifericos_impresoras", "red_conectividad", "energia_ups",
              "climatizacion_hvac", "servidores_rack", "error_software", "acceso_credenciales", "almacenamiento",
              "otros_fuera_de_alcance"]
NOMBRE_ES = {"equipo_computo": "Equipo de cómputo", "pantalla_monitor": "Pantalla / monitor",
             "perifericos_impresoras": "Periféricos e impresoras", "red_conectividad": "Red y conectividad",
             "energia_ups": "Energía y UPS", "climatizacion_hvac": "Climatización / HVAC",
             "servidores_rack": "Servidores y rack", "error_software": "Error de software",
             "acceso_credenciales": "Acceso y credenciales", "almacenamiento": "Almacenamiento",
             "otros_fuera_de_alcance": "Otros / fuera de alcance"}
IMPACTO = {"equipo_computo": 2, "pantalla_monitor": 1, "perifericos_impresoras": 1, "red_conectividad": 3, "energia_ups": 3,
           "climatizacion_hvac": 3, "servidores_rack": 3, "error_software": 2, "acceso_credenciales": 2,
           "almacenamiento": 2, "otros_fuera_de_alcance": 1}
AREA_POR_CATEGORIA = {
    "equipo_computo": "Soporte técnico en sitio",
    "pantalla_monitor": "Soporte en sitio - Periféricos y pantallas",
    "perifericos_impresoras": "Soporte en sitio - Periféricos y pantallas",
    "red_conectividad": "Redes y comunicaciones",
    "energia_ups": "Infraestructura y facilities",
    "climatizacion_hvac": "Infraestructura y facilities",
    "servidores_rack": "Operaciones de data center",
    "error_software": "Soporte de aplicaciones",
    "acceso_credenciales": "Seguridad y accesos",
    "almacenamiento": "Infraestructura y almacenamiento",
    "otros_fuera_de_alcance": "Mesa de ayuda N1 (triaje manual)",
}
AREAS = sorted(set(AREA_POR_CATEGORIA.values()))
NIVELES = ["Baja", "Media", "Alta"]

_ALC_AREA = ["todo mi equipo", "varios en el area", "toda el area", "todo el area", "somos varios", "several of us", "whole team",
             "whole sales area", "department"]
_ALC_SEDE = ["toda la sede", "todos los usuarios", "toda la oficina", "whole site", "every user", "whole office"]
_URG_ALTA = ["urgente", "critico", "no puedo trabajar", "inmediata", "urgent", "critical", "cannot work", "immediate", "asap"]
_URG_BAJA = ["cuando puedan", "no es urgente", "sin apuro", "cuando haya tiempo", "whenever", "not urgent", "no rush"]


def _contiene(t, lista):
    return [p for p in lista if p in t]


def calcular_prioridad(tipo, texto=""):
    """Matriz impacto x urgencia (estilo ITIL). Devuelve (prioridad, [motivos]).
    impacto = max(impacto de la categoria, impacto por alcance); score = impacto + urgencia; Alta >= 5, Media = 4, Baja <= 3."""
    t = limpiar_texto(texto)
    imp = IMPACTO.get(tipo, 1)
    motivos = ["impacto base de '%s' = %d (1 bajo, 3 alto)" % (NOMBRE_ES.get(tipo, tipo), imp)]
    if _contiene(t, _ALC_SEDE):
        imp = max(imp, 3); motivos.append("el texto indica alcance de toda la sede (impacto 3)")
    elif _contiene(t, _ALC_AREA):
        imp = max(imp, 2); motivos.append("el texto indica que afecta a varias personas (impacto >= 2)")
    urg = 2
    if _contiene(t, _URG_ALTA):
        urg = 3; motivos.append("palabras de urgencia alta: " + ", ".join(_contiene(t, _URG_ALTA)[:3]))
    elif _contiene(t, _URG_BAJA):
        urg = 1; motivos.append("el texto indica baja urgencia")
    s = imp + urg
    motivos.append("impacto %d + urgencia %d = %d" % (imp, urg, s))
    return ("Alta" if s >= 5 else ("Media" if s == 4 else "Baja")), motivos


def asignar_area(tipo):
    return AREA_POR_CATEGORIA.get(tipo, "Mesa de ayuda N1 (triaje manual)")


# ----------------------------------------------------------------------------
# 3. POLITICA DE RECONCILIACION ENTRE MODALIDADES (verificador de consistencia)
# ----------------------------------------------------------------------------
def reconciliar(tipo_texto, conf_texto, hay_imagen, tipo_imagen, conf_imagen, tau_texto=0.60, tau_imagen=0.60):
    """Retorna (estado, explicacion):
      'texto'      -> sin imagen o imagen no confiable: decide el texto (la fusion opera con la imagen ausente)
      'multimodal' -> texto e imagen confiables y COINCIDEN: se aplica la fusion texto+imagen
      'visual'     -> texto dudoso e imagen confiable: la evidencia visual desempata
      'conflicto'  -> texto e imagen confiables pero apuntan a categorias distintas: revision humana
    """
    if not hay_imagen:
        return "texto", "No se adjuntó imagen: decide solo la rama de texto."
    if conf_imagen < tau_imagen:
        return "texto", "Imagen poco confiable o fuera de dominio: se ignora y decide el texto."
    if conf_texto < tau_texto:
        return "visual", "Texto ambiguo; la imagen es reconocible (%s): la evidencia visual desempata." % NOMBRE_ES.get(tipo_imagen, tipo_imagen)
    if tipo_texto == tipo_imagen:
        return "multimodal", "Texto e imagen coinciden en '%s': se aplica la fusión multimodal." % NOMBRE_ES.get(tipo_texto, tipo_texto)
    return "conflicto", ("Contradicción: el texto indica '%s' con confianza alta, pero la imagen muestra '%s' con confianza alta. "
                         "Requiere revisión humana." % (NOMBRE_ES.get(tipo_texto, tipo_texto), NOMBRE_ES.get(tipo_imagen, tipo_imagen)))


# ----------------------------------------------------------------------------
# 4. MODELO DE COSTO-BENEFICIO (parametrizable)
# ----------------------------------------------------------------------------
def modelo_costos(tickets_dia=500, min_manual=3.0, costo_hora=18.0, cobertura_auto=0.70,
                  min_revision=1.0, tasa_error_manual=0.10, tasa_error_auto=0.05,
                  min_reasignacion=15.0, costo_infra_mes=60.0, dias_mes=22,
                  horas_desarrollo=480.0):
    """Todos los parametros son SUPUESTOS editables hasta medirlos (ver Guia).
    Moneda: soles (S/). Retorna dict con costos diarios, mensuales y retorno."""
    c_min = costo_hora / 60.0
    # Escenario manual
    triaje_m = tickets_dia * min_manual * c_min
    reasign_m = tickets_dia * tasa_error_manual * min_reasignacion * c_min
    manual_dia = triaje_m + reasign_m
    # Escenario con sistema: lo auto-ruteado solo cuesta inferencia; lo no cubierto se revisa/clasifica manualmente
    auto = tickets_dia * cobertura_auto
    resto = tickets_dia - auto
    triaje_a = resto * min_manual * c_min            # lo no cubierto se triaja manualmente
    muestreo = auto * 0.05 * min_revision * c_min                       # auditoria por muestreo (5 %)
    reasign_a = (auto * tasa_error_auto + resto * tasa_error_manual) * min_reasignacion * c_min
    sistema_dia = triaje_a + muestreo + reasign_a
    ahorro_dia = manual_dia - sistema_dia
    infra_dia = costo_infra_mes / dias_mes
    ahorro_neto_mes = (ahorro_dia - infra_dia) * dias_mes
    inversion = horas_desarrollo * costo_hora
    return {
        "manual_dia": round(manual_dia, 2), "sistema_dia": round(sistema_dia, 2),
        "ahorro_dia": round(ahorro_dia, 2), "ahorro_neto_mes": round(ahorro_neto_mes, 2),
        "horas_hombre_ahorradas_dia": round((manual_dia - sistema_dia) / costo_hora, 2),
        "inversion_desarrollo": round(inversion, 2),
        "meses_recuperacion": round(inversion / ahorro_neto_mes, 1) if ahorro_neto_mes > 0 else None,
    }
