"""
dataset_tools.py - Construccion del dataset multimodal de incidentes de TI (texto + imagen).

Uso (desde la carpeta del proyecto):
    python -m pip install icrawler pillow pandas
    python dataset_tools.py descargar            # 1) baja imagenes de internet a dataset/imagenes/<categoria>/
    python dataset_tools.py wikimedia            # 1a) alternativa fiable: fotos de Wikimedia Commons (licencia libre)
    python dataset_tools.py capturas             # 1b) genera capturas de error/login sinteticas (no hace falta capturar a mano)
    (revisa a mano las carpetas y BORRA las imagenes que no corresponden; agrega tus propias fotos)
    python dataset_tools.py revisar              # 2) cuenta imagenes por categoria
    python dataset_tools.py construir            # 3) limpia imagenes y genera dataset/tickets.csv

Opciones utiles:
    python dataset_tools.py descargar --por-categoria 120
    python dataset_tools.py descargar --solo climatizacion_hvac,servidores_rack
    python dataset_tools.py descargar --licencia-libre
"""
import os
import sys
import json
import math
import random
import argparse
from collections import Counter

RAIZ = "dataset"
DIR_IMG = os.path.join(RAIZ, "imagenes")        # entrada: imagenes por categoria (descargadas + las tuyas)
DIR_OK = os.path.join(RAIZ, "imagenes_ok")      # salida: imagenes validadas, sin duplicados, redimensionadas
CSV_OUT = os.path.join(RAIZ, "tickets.csv")
SEED = 42
MIN_LADO = 120          # px: se descartan imagenes mas pequenas
MAX_LADO = 640          # px: se redimensionan las mas grandes
UMBRAL_DUP = 2          # distancia Hamming (aHash 8x8) para considerar duplicada una imagen
MIN_RECOMENDADO = 60    # imagenes minimas por categoria para que el entrenamiento sea razonable
N_SOLO_TEXTO = 40       # tickets sin imagen por categoria

# ============================================================================= CATEGORIAS
# impacto: 1 bajo, 2 medio, 3 alto (afecta a mucha gente / servicio critico)
CATEGORIAS = {
    "equipo_computo": dict(nombre="Equipo de cómputo (laptop / PC)", impacto=2, area="Soporte técnico en sitio", foto=True,
        queries=["laptop will not turn on black screen", "broken laptop repair", "desktop computer open case dust",
                 "computadora laptop dañada", "laptop overheating fan", "pc no enciende"]),
    "pantalla_monitor": dict(nombre="Pantalla / monitor", impacto=1, area="Soporte en sitio - Periféricos y pantallas", foto=True,
        queries=["monitor flickering screen", "cracked laptop screen", "monitor no signal display",
                 "pantalla rota laptop", "lines on monitor screen defect", "black screen monitor"]),
    "perifericos_impresoras": dict(nombre="Periféricos e impresoras", impacto=1, area="Soporte en sitio - Periféricos y pantallas", foto=True,
        queries=["printer paper jam", "printer error office", "broken keyboard keys", "damaged computer mouse",
                 "impresora atascada papel", "printer out of toner"]),
    "red_conectividad": dict(nombre="Red y conectividad", impacto=3, area="Redes y comunicaciones", foto=True,
        queries=["network cables patch panel", "ethernet cable damaged", "wifi router blinking lights",
                 "network switch ports cables", "cableado de red oficina", "router no internet lights"]),
    "energia_ups": dict(nombre="Energía y UPS", impacto=3, area="Infraestructura y facilities", foto=True,
        queries=["uninterruptible power supply battery backup", "burnt power strip", "electrical panel office",
                 "power supply unit damaged computer", "APC UPS alarm battery backup", "tablero electrico oficina"]),
    "climatizacion_hvac": dict(nombre="Climatización / HVAC", impacto=3, area="Infraestructura y facilities", foto=True,
        queries=["air conditioning outdoor unit", "split air conditioner unit", "rooftop HVAC unit",
                 "industrial air conditioner", "aire acondicionado unidad exterior", "CRAC unit computer room"]),
    "servidores_rack": dict(nombre="Servidores y rack", impacto=3, area="Operaciones de data center", foto=True,
        queries=["server rack data center", "server hardware blinking red light", "rack mounted servers cables",
                 "blade server chassis", "sala de servidores rack", "server room"]),
    "error_software": dict(nombre="Error de software (captura de pantalla)", impacto=2, area="Soporte de aplicaciones", foto=False,
        queries=["windows blue screen of death", "windows error message dialog screenshot",
                 "application has stopped working screenshot", "no internet connection error screenshot",
                 "pantalla azul windows error", "software error popup screenshot"]),
    "acceso_credenciales": dict(nombre="Acceso y credenciales (captura)", impacto=2, area="Seguridad y accesos", foto=False,
        queries=["login failed incorrect password screenshot", "account locked out screenshot",
                 "multi factor authentication prompt screenshot", "password reset screen",
                 "access denied error screenshot", "vpn connection failed screenshot"]),
    "almacenamiento": dict(nombre="Almacenamiento", impacto=2, area="Infraestructura y almacenamiento", foto=True,
        queries=["hard drive failure", "disk full warning windows screenshot", "external hard drive damaged",
                 "NAS storage device", "low disk space warning", "disco duro dañado"]),
    "otros_fuera_de_alcance": dict(nombre="Otros / fuera de alcance", impacto=1, area="Mesa de ayuda N1 (triaje manual)", foto=True,
        queries=["office desk with plants", "mountain landscape", "city street buildings",
                 "coffee cup on table", "conference room empty", "office kitchen"]),
}
CATS = list(CATEGORIAS.keys())

# ============================================================================= TEXTOS (plantillas)
SINTOMAS = {
 "equipo_computo": {
  "es": ["mi laptop no enciende", "la computadora se apaga sola", "la PC está muy lenta y se cuelga", "mi equipo no arranca, solo parpadea una luz",
         "la laptop se sobrecalienta y hace mucho ruido", "la computadora se reinicia sin avisar", "el equipo no prende después de la actualización",
         "mi laptop se queda en negro al iniciar", "la PC no responde y tuve que apagarla a la fuerza", "se malogró mi computadora"],
  "en": ["my laptop will not turn on", "the computer shuts down by itself", "my PC is extremely slow and freezes", "the machine does not boot, only a light blinks",
         "the laptop overheats and the fan is very loud", "my computer keeps restarting"]},
 "pantalla_monitor": {
  "es": ["la pantalla parpadea", "el monitor se queda en negro", "aparecen líneas en la pantalla", "el monitor dice sin señal",
         "la pantalla de mi laptop está rota", "la imagen se ve borrosa y con manchas", "el monitor se apaga solo", "la pantalla tiene un color raro"],
  "en": ["the screen is flickering", "the monitor goes black", "there are lines on the display", "the monitor says no signal",
         "my laptop screen is cracked", "the picture looks blurry with spots"]},
 "perifericos_impresoras": {
  "es": ["la impresora no imprime", "la impresora tiene el papel atascado", "el teclado no responde algunas teclas", "el mouse no funciona",
         "la impresora marca error y no saca copias", "se acabó el tóner de la impresora", "el teclado se derramó café y no funciona", "la impresora imprime con rayas"],
  "en": ["the printer does not print", "paper is jammed in the printer", "some keys on my keyboard do not work", "my mouse is not working",
         "the printer shows an error and will not copy", "the printer is out of toner"]},
 "red_conectividad": {
  "es": ["no tengo internet", "el wifi se cae constantemente", "el cable de red está dañado", "no hay conexión en la oficina",
         "el router tiene las luces en rojo", "la red está muy lenta", "el punto de red de mi escritorio no da señal", "el switch del piso no responde"],
  "en": ["I have no internet", "the wifi keeps dropping", "the network cable is damaged", "there is no connection in the office",
         "the router lights are red", "the network is very slow"]},
 "energia_ups": {
  "es": ["se fue la luz en el área y el UPS está pitando", "el UPS marca alarma de batería", "la regleta se quemó", "hay olor a quemado en el tomacorriente",
         "el tablero eléctrico saltó y los equipos se apagaron", "la fuente de poder de la PC hizo chispa", "se corta la energía y los equipos se reinician", "el UPS no mantiene carga"],
  "en": ["power went out and the UPS is beeping", "the UPS shows a battery alarm", "the power strip burned out", "there is a burning smell from the outlet",
         "the breaker tripped and the equipment shut down", "the power supply sparked"]},
 "climatizacion_hvac": {
  "es": ["falla en el aire acondicionado del data center", "el aire acondicionado de la sala de servidores no enfría", "el equipo de climatización no enciende y huele a quemado",
         "la temperatura de la sala técnica está subiendo", "la unidad de aire acondicionado gotea y hace ruido", "el sistema HVAC está en alarma",
         "el aire del cuarto de servidores se apagó", "hace mucho calor en el data center"],
  "en": ["the data center air conditioning has failed", "the server room AC is not cooling", "the HVAC unit will not start and smells burnt",
         "the temperature in the technical room is rising", "the cooling unit is leaking and noisy", "the HVAC system is in alarm"]},
 "servidores_rack": {
  "es": ["el servidor tiene una luz roja", "el servidor no responde", "se cayó el servidor de archivos", "hay un cable suelto en el rack",
         "el servidor hace un pitido constante", "un disco del servidor aparece en falla", "el rack está desordenado y se desconectó un equipo", "el servidor se reinicia solo"],
  "en": ["the server has a red light", "the server is not responding", "the file server went down", "there is a loose cable in the rack",
         "the server is beeping constantly", "a server disk shows as failed"]},
 "error_software": {
  "es": ["me sale un error en pantalla", "aparece la pantalla azul de Windows", "el programa se cierra solo y muestra un mensaje", "la aplicación dice que dejó de funcionar",
         "me aparece un mensaje de error al abrir el sistema", "Windows muestra un error y se reinicia", "no puedo abrir Excel, sale un error", "el sistema se congela con un mensaje raro"],
  "en": ["I get an error on screen", "the Windows blue screen appears", "the program closes by itself and shows a message", "the application says it stopped working",
         "an error message appears when I open the system", "Windows shows an error and restarts"]},
 "acceso_credenciales": {
  "es": ["no puedo ingresar a mi cuenta", "olvidé mi contraseña", "mi usuario aparece bloqueado", "me dice contraseña incorrecta y la escribo bien",
         "no me llega el código de verificación", "no puedo conectarme a la VPN", "me niega el acceso al sistema", "necesito restablecer mi clave"],
  "en": ["I cannot log into my account", "I forgot my password", "my user account is locked", "it says wrong password but I type it correctly",
         "I do not receive the verification code", "I cannot connect to the VPN"]},
 "almacenamiento": {
  "es": ["mi disco duro hace ruidos raros", "el disco está lleno y no puedo guardar", "el disco externo no es reconocido", "se perdieron archivos de mi disco",
         "aparece una alerta de poco espacio en disco", "el almacenamiento compartido no abre", "el disco duro dejó de funcionar", "no puedo guardar archivos, dice que no hay espacio"],
  "en": ["my hard drive makes strange noises", "the disk is full and I cannot save", "the external drive is not recognized", "files disappeared from my disk",
         "I get a low disk space alert", "the shared storage will not open"]},
 "otros_fuera_de_alcance": {
  "es": ["solicito permiso para ausentarme el viernes", "necesito mi certificado de trabajo", "consulta sobre mi boleta de pago", "quiero reservar la sala de reuniones",
         "se acabó el café en la cocina", "pido cambio de escritorio", "necesito información del seguro médico", "solicito material de oficina"],
  "en": ["I request leave for Friday", "I need my employment certificate", "question about my payslip", "I want to book the meeting room",
         "we ran out of coffee in the kitchen", "please move my desk"]},
}
AMBIGUOS = {
    "es": ["no funciona, por favor ayuda", "tengo un problema, les adjunto la foto", "se malogró, revisen la imagen", "algo falló, ver evidencia adjunta",
           "no anda bien", "esto no funciona", "necesito ayuda con esto", "les envío la foto del problema", "hay una falla, mira la imagen", "no sé qué le pasó"],
    "en": ["it is not working, please help", "I have a problem, photo attached", "something broke, see the picture", "something failed, see attached evidence",
           "this is not working properly", "need help with this"],
}
PREFIJOS = {"es": ["", "", "Hola, ", "Buen día, ", "Buenas, ", "Estimados, "], "en": ["", "", "Hi, ", "Hello, ", "Dear team, "]}
CONTEXTO = {"es": ["", "", " desde ayer", " desde esta mañana", " desde hace dos días", " en mi oficina", " en el piso 3", " en la sala de reuniones"],
            "en": ["", "", " since yesterday", " since this morning", " for two days", " in my office", " on the 3rd floor"]}
ALCANCE_FRASES = {
    "usuario": {"es": ["", "", "solo me pasa a mí", "en mi puesto de trabajo"], "en": ["", "", "it only happens to me", "at my desk"]},
    "area": {"es": ["afecta a todo mi equipo", "somos varios en el área", "pasa en toda el área de ventas", "afecta a todo el área de contabilidad"],
             "en": ["it affects my whole team", "several of us in the department", "it affects the whole sales area"]},
    "sede": {"es": ["afecta a toda la sede", "todos los usuarios del edificio están afectados", "toda la oficina está sin servicio"],
             "en": ["it affects the whole site", "every user in the building is affected", "the whole office is down"]},
}
URGENCIA_FRASES = {
    1: {"es": ["cuando puedan", "no es urgente", "sin apuro", "cuando haya tiempo"], "en": ["whenever you can", "not urgent", "no rush"]},
    2: {"es": ["", "", "por favor revisar", "necesito ayuda pronto"], "en": ["", "", "please check", "need help soon"]},
    3: {"es": ["urgente", "es crítico", "no puedo trabajar", "necesitamos solución inmediata", "URGENTE"], "en": ["urgent", "this is critical", "I cannot work", "need an immediate fix", "ASAP"]},
}
ADJUNTO = {"es": ["adjunto foto", "adjunto captura", "les envío la imagen", "ver foto adjunta"], "en": ["photo attached", "screenshot attached", "see attached image"]}
ALC_PESOS = {  # (usuario, area, sede)
    "equipo_computo": (.85, .13, .02), "pantalla_monitor": (.90, .09, .01), "perifericos_impresoras": (.85, .13, .02),
    "red_conectividad": (.40, .35, .25), "energia_ups": (.30, .35, .35), "climatizacion_hvac": (.10, .30, .60),
    "servidores_rack": (.10, .30, .60), "error_software": (.70, .25, .05), "acceso_credenciales": (.80, .15, .05),
    "almacenamiento": (.50, .35, .15), "otros_fuera_de_alcance": (1., 0., 0.),
}


def calcular_prioridad(cat, alcance, urgencia):
    """Matriz impacto x urgencia (estilo ITIL). impacto = max(impacto base, segun alcance). Score = impacto + urgencia."""
    imp = CATEGORIAS[cat]["impacto"]
    imp = max(imp, {"usuario": 1, "area": 2, "sede": 3}[alcance])
    s = imp + urgencia
    return "Alta" if s >= 5 else ("Media" if s == 4 else "Baja")


def quitar_tildes(s):
    for a, b in zip("áéíóúÁÉÍÓÚ", "aeiouAEIOU"):
        s = s.replace(a, b)
    return s


def armar_texto(base, idioma, alcance, urgencia, con_imagen, rng, ambiguo=False):
    pref = rng.choice(PREFIJOS[idioma])
    ctx = "" if ambiguo else rng.choice(CONTEXTO[idioma])
    partes = [pref + base + ctx]
    for frase in (rng.choice(ALCANCE_FRASES[alcance][idioma]), rng.choice(URGENCIA_FRASES[urgencia][idioma])):
        if frase:
            partes.append(frase)
    if con_imagen and rng.random() < 0.6:
        partes.append(rng.choice(ADJUNTO[idioma]))
    t = ". ".join(partes)
    if pref == "" and rng.random() < 0.25:
        t = t[0].lower() + t[1:]
    if rng.random() < 0.15:
        t = quitar_tildes(t)
    if rng.random() < 0.10:
        t = t.lower()
    return t


# ============================================================================= IMAGENES
def listar_imagenes(carpeta):
    exts = (".jpg", ".jpeg", ".png", ".webp", ".bmp")
    return sorted(os.path.join(carpeta, f) for f in os.listdir(carpeta) if f.lower().endswith(exts)) if os.path.isdir(carpeta) else []


def cmd_descargar(args):
    import time
    try:
        from icrawler.builtin import BingImageCrawler
    except ImportError:
        print("Falta icrawler. Instala con:  python -m pip install icrawler")
        return
    cats = args.solo.split(",") if args.solo else CATS
    for cat in cats:
        if cat not in CATEGORIAS:
            print("Categoria desconocida:", cat)
            continue
        info = CATEGORIAS[cat]
        destino = os.path.join(DIR_IMG, cat)
        os.makedirs(destino, exist_ok=True)
        existentes = len(listar_imagenes(destino))
        if existentes >= args.por_categoria:
            print("\n=== %s: ya tiene %d imagenes, se omite ===" % (cat, existentes))
            continue
        n_q = max(10, math.ceil((args.por_categoria - existentes) * 1.5 / len(info["queries"])))
        print("\n=== %s (tiene %d, objetivo %d) ===" % (cat, existentes, args.por_categoria))
        filtros = {}
        if info["foto"]:
            filtros["type"] = "photo"
        if args.licencia_libre:
            filtros["license"] = "noncommercial"
        for q in info["queries"]:
            if len(listar_imagenes(destino)) >= args.por_categoria:
                break
            antes = len(listar_imagenes(destino))
            for intento in (1, 2):
                try:
                    crawler = BingImageCrawler(feeder_threads=1, parser_threads=1, downloader_threads=2, storage={"root_dir": destino})
                    crawler.crawl(keyword=q, max_num=n_q, filters=filtros or None, offset=args.offset, file_idx_offset="auto")
                except Exception as e:
                    print("  (aviso) fallo la consulta '%s': %s" % (q, e))
                if len(listar_imagenes(destino)) > antes:
                    break
                if intento == 1:
                    print("  Sin resultados para '%s'. Espero %d s y reintento (Bing limita las descargas rapidas)..." % (q, args.espera))
                    time.sleep(args.espera)
            time.sleep(args.pausa)
        print("   -> %d archivos en %s" % (len(listar_imagenes(destino)), destino))
    print("\nListo. Ejecuta:  python dataset_tools.py revisar")


# ============================================================================= DESCARGA DESDE WIKIMEDIA COMMONS (API oficial, licencias libres)
WIKI_QUERIES = {
    "equipo_computo": ["laptop computer", "broken laptop", "desktop computer interior", "computer motherboard dust", "notebook computer repair", "personal computer case"],
    "pantalla_monitor": ["computer monitor", "cracked screen", "LCD monitor defect", "flat panel display", "laptop screen", "broken LCD"],
    "perifericos_impresoras": ["laser printer", "inkjet printer", "computer keyboard", "computer mouse", "paper jam printer", "printer toner"],
    "red_conectividad": ["network switch", "patch panel", "ethernet cable", "wireless router", "structured cabling", "network cables rack"],
    "energia_ups": ["uninterruptible power supply", "APC Smart-UPS", "UPS battery backup computer", "surge protector power strip", "electrical distribution board", "circuit breaker panel"],
    "climatizacion_hvac": ["air conditioner outdoor unit", "split air conditioner", "rooftop air conditioning unit", "air handling unit", "industrial air conditioner", "air conditioning condenser", "window air conditioner", "ductless mini split"],
    "servidores_rack": ["server rack", "data center", "rack server", "server room", "blade server", "computer cluster"],
    "almacenamiento": ["hard disk drive", "hard drive interior", "external hard drive", "network attached storage", "solid state drive", "disk array"],
    "otros_fuera_de_alcance": ["city street buildings", "office kitchen", "coffee cup", "park trees", "empty meeting room", "food plate",
                               "dog", "bicycle", "bookshelf", "empty classroom", "furniture chair", "beach sand", "mountain landscape"],
}
WIKI_API = "https://commons.wikimedia.org/w/api.php"
WIKI_UA = "ProyectoAPF-MesaAyudaTI/1.0 (trabajo academico; uso educativo)"


def _http_json(url, intentos=3):
    import urllib.request
    import time
    for i in range(intentos):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": WIKI_UA})
            with urllib.request.urlopen(req, timeout=30) as r:
                return json.loads(r.read().decode("utf-8"))
        except Exception:
            if i == intentos - 1:
                raise
            time.sleep(3 * (i + 1))


def _http_bytes(url, intentos=3):
    import urllib.request
    import time
    for i in range(intentos):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": WIKI_UA})
            with urllib.request.urlopen(req, timeout=40) as r:
                return r.read()
        except Exception:
            if i == intentos - 1:
                raise
            time.sleep(4 * (i + 1))


def _sin_html(t):
    import re
    return re.sub(r"\s+", " ", re.sub(r"<[^>]+>", "", t or "")).strip()


def cmd_wikimedia(args):
    import time
    import csv
    import io
    import urllib.parse
    from PIL import Image
    cats = args.solo.split(",") if args.solo else [c for c in CATS if c in WIKI_QUERIES]
    ruta_atr = os.path.join(RAIZ, "atribuciones.csv")
    os.makedirs(RAIZ, exist_ok=True)
    ya = set()
    if os.path.exists(ruta_atr):
        with open(ruta_atr, encoding="utf-8-sig", newline="") as f:
            ya = {r["titulo"] for r in csv.DictReader(f)}
    nuevo_csv = not os.path.exists(ruta_atr)
    fa = open(ruta_atr, "a", encoding="utf-8-sig", newline="")
    w = csv.DictWriter(fa, fieldnames=["archivo", "categoria", "titulo", "autor", "licencia", "url_pagina"])
    if nuevo_csv:
        w.writeheader()
    try:
        for cat in cats:
            if cat not in WIKI_QUERIES:
                print("Categoria sin consultas de Wikimedia:", cat)
                continue
            destino = os.path.join(DIR_IMG, cat)
            os.makedirs(destino, exist_ok=True)
            n_act = len(listar_imagenes(destino))
            print("\n=== %s (tiene %d, objetivo %d) ===" % (cat, n_act, args.por_categoria))
            if n_act >= args.por_categoria:
                print("   ya esta completa")
                continue
            idx = 0
            tope = math.ceil((args.por_categoria - n_act) / len(WIKI_QUERIES[cat])) + 2   # reparte entre todas las busquedas
            for q in WIKI_QUERIES[cat]:
                if n_act >= args.por_categoria:
                    break
                de_esta = 0
                offset = args.offset
                for _pagina in range(4):
                    if n_act >= args.por_categoria or de_esta >= tope:
                        break
                    params = {"action": "query", "format": "json", "generator": "search", "gsrsearch": q + " filetype:bitmap",
                              "gsrnamespace": 6, "gsrlimit": 40, "gsroffset": offset, "prop": "imageinfo",
                              "iiprop": "url|mime|size|extmetadata", "iiurlwidth": 960}
                    try:
                        datos = _http_json(WIKI_API + "?" + urllib.parse.urlencode(params))
                    except Exception as e:
                        print("  (aviso) no se pudo consultar '%s': %s" % (q, e))
                        break
                    paginas = list((datos.get("query") or {}).get("pages", {}).values())
                    paginas.sort(key=lambda p: p.get("index", 0))
                    for p in paginas:
                        if n_act >= args.por_categoria or de_esta >= tope:
                            break
                        info = (p.get("imageinfo") or [{}])[0]
                        titulo = p.get("title", "")
                        if info.get("mime") != "image/jpeg" or titulo in ya or not info.get("thumburl"):
                            continue
                        if min(info.get("width", 0), info.get("height", 0)) < 400:
                            continue
                        try:
                            contenido = _http_bytes(info["thumburl"])
                            Image.open(io.BytesIO(contenido)).verify()
                        except Exception:
                            continue
                        idx += 1
                        nombre = "wiki_%s_%04d.jpg" % (cat, len(listar_imagenes(destino)) + 1)
                        with open(os.path.join(destino, nombre), "wb") as f:
                            f.write(contenido)
                        meta = info.get("extmetadata") or {}
                        w.writerow({"archivo": "%s/%s" % (cat, nombre), "categoria": cat, "titulo": titulo,
                                    "autor": _sin_html((meta.get("Artist") or {}).get("value", "")),
                                    "licencia": (meta.get("LicenseShortName") or {}).get("value", ""),
                                    "url_pagina": info.get("descriptionurl", "")})
                        fa.flush()
                        ya.add(titulo)
                        n_act += 1
                        de_esta += 1
                        time.sleep(args.pausa)
                    cont = datos.get("continue") or {}
                    if "gsroffset" not in cont:
                        break
                    offset = cont["gsroffset"]
            print("   -> %d archivos en %s" % (len(listar_imagenes(destino)), destino))
    finally:
        fa.close()
    print("\nListo. Se guardo la atribucion de cada foto en %s (sirve para el informe)." % ruta_atr)
    print("Ahora revisa las carpetas a mano y luego ejecuta:  python dataset_tools.py revisar")



def cmd_revisar(_):
    print("%-26s %s" % ("categoria", "imagenes"))
    falta = False
    for cat in CATS:
        n = len(listar_imagenes(os.path.join(DIR_IMG, cat)))
        marca = "" if n >= MIN_RECOMENDADO else "   <-- faltan (recomendado >= %d)" % MIN_RECOMENDADO
        falta |= n < MIN_RECOMENDADO
        print("%-26s %4d%s" % (cat, n, marca))
    if not falta:
        print("\nTodo listo: ejecuta  python dataset_tools.py construir")


def _ahash(im, n=8):
    from PIL import Image
    g = im.convert("L").resize((n, n), Image.LANCZOS)
    px = list(g.tobytes())
    m = sum(px) / len(px)
    return sum(1 << i for i, p in enumerate(px) if p > m)


def limpiar_imagenes():
    """Valida, elimina duplicados (dentro y entre categorias) y guarda copias normalizadas en DIR_OK."""
    from PIL import Image
    os.makedirs(DIR_OK, exist_ok=True)
    vistos, buenas, desc = [], {c: [] for c in CATS}, Counter()
    for cat in CATS:
        carpeta_ok = os.path.join(DIR_OK, cat)
        os.makedirs(carpeta_ok, exist_ok=True)
        for f in os.listdir(carpeta_ok):
            os.remove(os.path.join(carpeta_ok, f))
        k = 0
        for ruta in listar_imagenes(os.path.join(DIR_IMG, cat)):
            try:
                with Image.open(ruta) as im:
                    im.load()
                    im = im.convert("RGB")
            except Exception:
                desc["corrupta"] += 1
                continue
            w, h = im.size
            if min(w, h) < MIN_LADO or max(w, h) / max(1, min(w, h)) > 4:
                desc["muy pequena o aspecto raro"] += 1
                continue
            hh = _ahash(im)
            sintetica = os.path.basename(ruta).startswith("gen_")
            if not sintetica and any(bin(hh ^ v).count("1") <= UMBRAL_DUP for v in vistos):
                desc["duplicada"] += 1
                continue
            if not sintetica:
                vistos.append(hh)
            if max(w, h) > MAX_LADO:
                s = MAX_LADO / max(w, h)
                im = im.resize((int(w * s), int(h * s)), Image.LANCZOS)
            k += 1
            destino = os.path.join(carpeta_ok, "%s_%04d.jpg" % (cat, k))
            im.save(destino, quality=90)
            buenas[cat].append(destino.replace("\\", "/"))
    return buenas, desc


# ============================================================================= CONSTRUCCION DEL CSV
def repartir(lista, rng, p_test=0.15, p_val=0.15):
    lista = list(lista)
    rng.shuffle(lista)
    n = len(lista)
    n_te, n_va = max(1, round(n * p_test)), max(1, round(n * p_val))
    return {"test": lista[:n_te], "val": lista[n_te:n_te + n_va], "train": lista[n_te + n_va:]}


def cmd_construir(_):
    import pandas as pd
    rng = random.Random(SEED)
    buenas, desc = limpiar_imagenes()
    print("Imagenes validas por categoria:", {c: len(v) for c, v in buenas.items()})
    if desc:
        print("Descartadas:", dict(desc))
    vacias = [c for c in CATS if len(buenas[c]) < 5]
    if vacias:
        print("\nERROR: estas categorias tienen menos de 5 imagenes validas:", vacias)
        print("Descarga o agrega imagenes y vuelve a ejecutar.")
        return
    pobres = [c for c in CATS if len(buenas[c]) < MIN_RECOMENDADO]
    if pobres:
        print("AVISO: menos de %d imagenes en %s (el dataset se genera igual, pero conviene ampliar)." % (MIN_RECOMENDADO, pobres))

    filas, usados = [], {}
    contador = [0]

    def texto_unico(split, fabricar):
        for _ in range(60):
            t = fabricar()
            if t not in usados:
                usados[t] = split
                return t
        t = fabricar()
        usados.setdefault(t, split)
        return t

    def nueva_fila(split, tipo_ticket, idioma, texto, imagen, c_txt, c_img, c_fin, prio, area, alc, urg):
        contador[0] += 1
        filas.append(dict(id_ticket="T%05d" % contador[0], split=split, tipo_ticket=tipo_ticket, idioma=idioma, texto=texto,
                          imagen=imagen, categoria_texto=c_txt, categoria_imagen=c_img, categoria_final=c_fin,
                          prioridad=prio, area=area, alcance=alc, urgencia=urg))

    def muestrear(cat):
        alc = rng.choices(["usuario", "area", "sede"], weights=ALC_PESOS[cat])[0]
        urg = rng.choices([1, 2, 3], weights=[.2, .45, .35])[0]
        if cat in ("climatizacion_hvac", "servidores_rack", "energia_ups"):
            urg = rng.choices([1, 2, 3], weights=[.05, .35, .60])[0]
        return alc, urg, rng.choices(["es", "en"], weights=[.75, .25])[0]

    for cat in CATS:
        area = CATEGORIAS[cat]["area"]
        for split, imgs in repartir(buenas[cat], rng).items():
            for img in imgs:
                # (a) ticket con texto claro + imagen coherente
                alc, urg, idi = muestrear(cat)
                t = texto_unico(split, lambda: armar_texto(rng.choice(SINTOMAS[cat][idi]), idi, alc, urg, True, rng))
                nueva_fila(split, "claro", idi, t, img, cat, cat, cat, calcular_prioridad(cat, alc, urg), area, alc, urg)
                # (b) ticket con texto AMBIGUO: la imagen decide la categoria
                alc, urg, idi = muestrear(cat)
                t = texto_unico(split, lambda: armar_texto(rng.choice(AMBIGUOS[idi]), idi, alc, urg, True, rng, ambiguo=True))
                nueva_fila(split, "ambiguo", idi, t, img, "(ambiguo)", cat, cat, calcular_prioridad(cat, alc, urg), area, alc, urg)
                # (c) CONFLICTO (solo val/test): el texto habla de otra categoria distinta a la imagen
                if split != "train" and cat != "otros_fuera_de_alcance" and rng.random() < 0.30:
                    otra = rng.choice([c for c in CATS if c not in (cat, "otros_fuera_de_alcance")])
                    alc, urg, idi = muestrear(otra)
                    t = texto_unico(split, lambda: armar_texto(rng.choice(SINTOMAS[otra][idi]), idi, alc, urg, True, rng))
                    nueva_fila(split, "conflicto", idi, t, img, otra, cat, "CONFLICTO", "", "Revisión humana", alc, urg)
        # (d) tickets solo texto (sin imagen): entrenan el caso "falta la imagen"
        for split, cuantos in zip(("train", "val", "test"), (round(N_SOLO_TEXTO * .70), round(N_SOLO_TEXTO * .15), round(N_SOLO_TEXTO * .15))):
            for _ in range(cuantos):
                alc, urg, idi = muestrear(cat)
                t = texto_unico(split, lambda: armar_texto(rng.choice(SINTOMAS[cat][idi]), idi, alc, urg, False, rng))
                nueva_fila(split, "solo_texto", idi, t, "", cat, "", cat, calcular_prioridad(cat, alc, urg), area, alc, urg)

    df = pd.DataFrame(filas)
    df.to_csv(CSV_OUT, index=False, encoding="utf-8-sig")
    resumen = {"semilla": SEED, "total_tickets": int(len(df)), "imagenes_por_categoria": {c: len(v) for c, v in buenas.items()},
               "tickets_por_split": df["split"].value_counts().to_dict(), "tickets_por_tipo": df["tipo_ticket"].value_counts().to_dict(),
               "prioridad": df[df["prioridad"] != ""]["prioridad"].value_counts().to_dict(),
               "descartadas": dict(desc)}
    with open(os.path.join(RAIZ, "ficha_dataset.json"), "w", encoding="utf-8") as f:
        json.dump(resumen, f, ensure_ascii=False, indent=2)

    # control anti-fuga: ninguna imagen ni texto en mas de un split
    img_split = df[df["imagen"] != ""].groupby("imagen")["split"].nunique()
    txt_split = df.groupby("texto")["split"].nunique()
    print("\n=== DATASET GENERADO ===")
    print("Archivo:", CSV_OUT, "| tickets:", len(df))
    print(pd.crosstab(df["split"], df["tipo_ticket"]))
    print("\nPrioridad:", resumen["prioridad"])
    print("Imagenes en mas de un split (debe ser 0):", int((img_split > 1).sum()))
    print("Textos en mas de un split (debe ser 0):", int((txt_split > 1).sum()))
    print("Ficha para el informe: %s" % os.path.join(RAIZ, "ficha_dataset.json"))


# ============================================================================= CAPTURAS SINTETICAS (sin tomar capturas a mano)
def _fuente(tam, negrita=False):
    from PIL import ImageFont
    nombres = ["segoeuib.ttf", "arialbd.ttf", "DejaVuSans-Bold.ttf"] if negrita else ["segoeui.ttf", "arial.ttf", "DejaVuSans.ttf"]
    for n in nombres:
        try:
            return ImageFont.truetype(n, tam)
        except OSError:
            continue
    return ImageFont.load_default(tam)


def _envolver(d, texto, f, ancho):
    lineas, act = [], ""
    for p in texto.split():
        prueba = (act + " " + p).strip()
        if d.textlength(prueba, font=f) <= ancho:
            act = prueba
        else:
            lineas.append(act)
            act = p
    lineas.append(act)
    return lineas


def _fondo(rng, W, H):
    from PIL import Image, ImageDraw
    c1 = rng.choice([(0, 120, 215), (32, 32, 40), (20, 90, 100), (60, 60, 70), (90, 40, 110), (30, 70, 40), (200, 200, 205), (235, 235, 240)])
    img = Image.new("RGB", (W, H), c1)
    d = ImageDraw.Draw(img)
    modo = rng.choice(["solido", "degradado", "ventanas"])
    if modo == "degradado":
        for y in range(H):
            k = y / H
            d.line([(0, y), (W, y)], fill=tuple(int(c * (1 - 0.5 * k)) for c in c1))
    if modo == "ventanas":
        for _ in range(rng.randint(2, 4)):
            x0, y0 = rng.randint(0, W // 2), rng.randint(0, H // 2)
            x1, y1 = x0 + rng.randint(250, 520), y0 + rng.randint(150, 330)
            d.rectangle([x0, y0, x1, y1], fill=(245, 245, 248), outline=(150, 150, 160))
            d.rectangle([x0, y0, x1, y0 + 26], fill=rng.choice([(60, 90, 160), (90, 90, 100), (40, 120, 90)]))
            for k in range(rng.randint(3, 7)):
                d.line([(x0 + 14, y0 + 48 + k * 22), (x1 - rng.randint(20, 150), y0 + 48 + k * 22)], fill=(190, 190, 200), width=6)
    if rng.random() < 0.7:
        d.rectangle([0, H - 40, W, H], fill=(22, 22, 30))
        for k in range(rng.randint(3, 7)):
            d.rectangle([14 + k * 44, H - 30, 40 + k * 44, H - 10], fill=rng.choice([(70, 130, 220), (220, 140, 40), (90, 190, 120), (200, 80, 90)]))
    return img


def _icono(d, x, y, tipo, r=22):
    if tipo == "error":
        d.ellipse([x - r, y - r, x + r, y + r], fill=(200, 35, 35))
        d.line([(x - 9, y - 9), (x + 9, y + 9)], fill="white", width=5)
        d.line([(x - 9, y + 9), (x + 9, y - 9)], fill="white", width=5)
    elif tipo == "aviso":
        d.polygon([(x, y - r), (x - r, y + r - 4), (x + r, y + r - 4)], fill=(240, 190, 20))
        d.text((x, y + 4), "!", fill=(40, 30, 0), font=_fuente(26, True), anchor="mm")
    else:
        d.ellipse([x - r, y - r, x + r, y + r], fill=(40, 120, 220))
        d.text((x, y), "i", fill="white", font=_fuente(26, True), anchor="mm")


def _dialogo(img, rng, titulo, mensaje, botones, icono):
    from PIL import ImageDraw
    d = ImageDraw.Draw(img)
    W, H = img.size
    ww = rng.randint(430, 560)
    f_msg, f_tit, f_btn = _fuente(rng.choice([17, 18, 19])), _fuente(15, True), _fuente(16)
    lineas = _envolver(d, mensaje, f_msg, ww - 120)
    hh = 36 + 40 + len(lineas) * 26 + 90
    x0 = rng.randint(30, max(31, W - ww - 30))
    y0 = rng.randint(20, max(21, H - hh - 70))
    d.rectangle([x0 + 7, y0 + 7, x0 + ww + 7, y0 + hh + 7], fill=(0, 0, 0))
    d.rectangle([x0, y0, x0 + ww, y0 + hh], fill=rng.choice([(255, 255, 255), (243, 243, 243), (32, 32, 36)]), outline=(120, 120, 130))
    oscuro = img.getpixel((x0 + 5, y0 + hh - 5))[0] < 100
    d.rectangle([x0, y0, x0 + ww, y0 + 32], fill=rng.choice([(255, 255, 255), (40, 100, 180), (225, 225, 230)]) if not oscuro else (55, 55, 62))
    barra = img.getpixel((x0 + 5, y0 + 5))
    d.text((x0 + 12, y0 + 16), titulo, fill=("white" if sum(barra) < 450 else (20, 20, 20)), font=f_tit, anchor="lm")
    d.text((x0 + ww - 18, y0 + 16), "x", fill=("white" if sum(barra) < 450 else (20, 20, 20)), font=f_tit, anchor="mm")
    _icono(d, x0 + 48, y0 + 74, icono)
    col = (240, 240, 240) if oscuro else (20, 20, 20)
    for i, l in enumerate(lineas):
        d.text((x0 + 92, y0 + 52 + i * 26), l, fill=col, font=f_msg)
    bx = x0 + ww - 16
    for b in reversed(botones):
        w = int(d.textlength(b, font=f_btn)) + 36
        d.rectangle([bx - w, y0 + hh - 52, bx, y0 + hh - 18], fill=(225, 225, 228) if not oscuro else (70, 70, 78), outline=(130, 130, 140))
        d.text((bx - w / 2, y0 + hh - 35), b, fill=col, font=f_btn, anchor="mm")
        bx -= w + 10


def _bsod(rng, W, H, idi):
    from PIL import Image, ImageDraw
    img = Image.new("RGB", (W, H), rng.choice([(0, 120, 215), (0, 90, 170), (16, 16, 120)]))
    d = ImageDraw.Draw(img)
    codigos = ["CRITICAL_PROCESS_DIED", "KERNEL_DATA_INPAGE_ERROR", "IRQL_NOT_LESS_OR_EQUAL", "MEMORY_MANAGEMENT",
               "SYSTEM_SERVICE_EXCEPTION", "PAGE_FAULT_IN_NONPAGED_AREA", "INACCESSIBLE_BOOT_DEVICE", "DRIVER_IRQL_NOT_LESS_OR_EQUAL"]
    m = int(W * .09)
    d.text((m, int(H * .12)), ":(", fill="white", font=_fuente(int(H * .2)))
    msg = ("Tu PC tuvo un problema y debe reiniciarse. Solo estamos recopilando información sobre el error y, a continuación, la reiniciaremos."
           if idi == "es" else "Your PC ran into a problem and needs to restart. We're just collecting some error info, and then we'll restart for you.")
    f = _fuente(int(H * .042))
    y = int(H * .44)
    for l in _envolver(d, msg, f, W - 2 * m):
        d.text((m, y), l, fill="white", font=f)
        y += int(H * .06)
    d.text((m, y + 10), "%d%% %s" % (rng.choice([0, 12, 34, 57, 80, 100]), "completado" if idi == "es" else "complete"), fill="white", font=f)
    f2 = _fuente(int(H * .03))
    d.text((m, int(H * .84)), ("Código de detención: " if idi == "es" else "Stop code: ") + rng.choice(codigos), fill="white", font=f2)
    return img


def _pagina_error(rng, W, H, idi):
    from PIL import Image, ImageDraw
    img = Image.new("RGB", (W, H), (248, 248, 250))
    d = ImageDraw.Draw(img)
    d.rectangle([0, 0, W, 54], fill=(222, 225, 230))
    d.rectangle([90, 12, W - 90, 42], fill="white", outline=(190, 190, 195))
    d.text((106, 27), rng.choice(["intranet.empresa.local/portal", "https://erp.empresa.com", "sistemas.empresa.pe/login"]), fill=(60, 60, 60), font=_fuente(15), anchor="lm")
    cod = rng.choice(["ERR_CONNECTION_TIMED_OUT", "ERR_INTERNET_DISCONNECTED", "ERR_NAME_NOT_RESOLVED", "ERR_CONNECTION_REFUSED"])
    t = (rng.choice(["No hay conexión a Internet", "No se puede acceder a este sitio", "Este sitio no está disponible"]) if idi == "es"
         else rng.choice(["No internet connection", "This site can't be reached", "This page isn't working"]))
    d.text((int(W * .14), int(H * .28)), t, fill=(40, 40, 45), font=_fuente(int(H * .06), True))
    sub = "Comprueba el cable de red, el módem y el router." if idi == "es" else "Check the network cable, modem and router."
    d.text((int(W * .14), int(H * .42)), sub, fill=(90, 90, 95), font=_fuente(int(H * .035)))
    d.text((int(W * .14), int(H * .52)), cod, fill=(120, 120, 125), font=_fuente(int(H * .03)))
    return img


def _tarjeta(img, rng, titulo, filas, mensaje, boton, color_msg=(200, 40, 40)):
    from PIL import ImageDraw
    d = ImageDraw.Draw(img)
    W, H = img.size
    cw, ch = rng.randint(380, 440), 120 + len(filas) * 64 + (46 if mensaje else 0) + 70
    x0, y0 = (W - cw) // 2 + rng.randint(-60, 60), max(20, (H - ch) // 2 - 20 + rng.randint(-20, 20))
    d.rectangle([x0 + 6, y0 + 6, x0 + cw + 6, y0 + ch + 6], fill=(0, 0, 0))
    d.rectangle([x0, y0, x0 + cw, y0 + ch], fill=(255, 255, 255), outline=(180, 180, 190))
    d.text((x0 + 28, y0 + 40), titulo, fill=(30, 30, 35), font=_fuente(26, True), anchor="lm")
    y = y0 + 80
    for etiqueta, valor in filas:
        d.text((x0 + 28, y), etiqueta, fill=(90, 90, 100), font=_fuente(14))
        d.rectangle([x0 + 28, y + 20, x0 + cw - 28, y + 52], outline=(160, 160, 170), fill=(252, 252, 253))
        d.text((x0 + 38, y + 36), valor, fill=(30, 30, 35), font=_fuente(16), anchor="lm")
        y += 64
    if mensaje:
        f = _fuente(15)
        for i, l in enumerate(_envolver(d, mensaje, f, cw - 56)):
            d.text((x0 + 28, y + 4 + i * 20), l, fill=color_msg, font=f)
        y += 46
    d.rectangle([x0 + 28, y + 8, x0 + cw - 28, y + 46], fill=rng.choice([(0, 100, 200), (30, 120, 70), (60, 60, 140)]))
    d.text((x0 + cw / 2, y + 27), boton, fill="white", font=_fuente(17, True), anchor="mm")


def _crear_captura(cat, k, rng):
    from PIL import ImageFilter
    W, H = rng.choice([(960, 600), (1280, 720), (800, 600), (1024, 640)])
    idi = rng.choices(["es", "en"], weights=[.7, .3])[0]
    es = idi == "es"
    tipo = k % 5
    if cat == "error_software":
        if tipo == 0:
            img = _bsod(rng, W, H, idi)
        elif tipo == 1:
            img = _pagina_error(rng, W, H, idi)
        else:
            img = _fondo(rng, W, H)
            apps = ["Microsoft Excel", "Microsoft Word", "Sistema ERP", "Outlook", "Explorador de archivos", "Chrome", "SAP GUI", "Adobe Reader"]
            msgs_es = ["El programa ha dejado de funcionar correctamente. Windows cerrará el programa.", "No se puede abrir el archivo porque está dañado o tiene un formato no válido.",
                       "Error 0x80070005: acceso denegado al archivo solicitado.", "Se produjo un error inesperado. Código de error 0xC0000005.",
                       "La aplicación no responde. ¿Desea esperar o cerrar el programa?", "Error de ejecución '217': no se pudo completar la operación.",
                       "No hay suficiente memoria para completar esta operación."]
            msgs_en = ["The program has stopped working. Windows will close the program.", "The file cannot be opened because it is corrupted or in an invalid format.",
                       "Error 0x80070005: access to the requested file was denied.", "An unexpected error occurred. Error code 0xC0000005.",
                       "The application is not responding. Do you want to wait or close the program?", "Runtime error '217': the operation could not be completed.",
                       "There is not enough memory to complete this operation."]
            _dialogo(img, rng, rng.choice(apps), rng.choice(msgs_es if es else msgs_en),
                     rng.choice([["Cerrar programa"], ["Aceptar"], ["Reintentar", "Cancelar"]] if es else [["Close program"], ["OK"], ["Retry", "Cancel"]]),
                     rng.choice(["error", "error", "aviso"]))
    else:
        if tipo in (0, 1):
            img = _fondo(rng, W, H)
            msgs = (["Contraseña incorrecta. Inténtalo de nuevo.", "El usuario o la contraseña no son válidos.", "Credenciales no válidas. Intentos restantes: 2."] if es
                    else ["Incorrect password. Please try again.", "The username or password is not valid.", "Invalid credentials. Attempts remaining: 2."])
            _tarjeta(img, rng, "Iniciar sesión" if es else "Sign in",
                     [("Usuario" if es else "Username", rng.choice(["usuario.demo", "jperez", "u123456", "soporte.ti", "cuenta@empresa.com"])),
                      ("Contraseña" if es else "Password", "\u2022" * rng.randint(6, 12))], rng.choice(msgs), "Ingresar" if es else "Sign in")
        elif tipo == 2:
            img = _fondo(rng, W, H)
            m = rng.choice(["Su cuenta ha sido bloqueada por demasiados intentos fallidos. Contacte con el administrador.", "Cuenta deshabilitada. Comuníquese con la mesa de ayuda."] if es
                           else ["Your account has been locked after too many failed attempts. Contact your administrator.", "Account disabled. Please contact the help desk."])
            _dialogo(img, rng, "Seguridad" if es else "Security", m, ["Aceptar"] if es else ["OK"], rng.choice(["error", "aviso"]))
        elif tipo == 3:
            img = _fondo(rng, W, H)
            digitos = "".join(rng.choice("0123456789") for _ in range(rng.randint(0, 6)))
            msg = rng.choice(["El código ha caducado. Solicita uno nuevo.", "Código de verificación incorrecto."] if es else ["The code has expired. Request a new one.", "Incorrect verification code."])
            _tarjeta(img, rng, "Verificación en dos pasos" if es else "Two-step verification",
                     [("Código de 6 dígitos" if es else "6-digit code", " ".join(digitos) if digitos else "")], msg, "Verificar" if es else "Verify")
        else:
            img = _fondo(rng, W, H)
            m = rng.choice(["Acceso denegado. No tiene permisos para acceder a este recurso. Error 403.", "No se pudo establecer la conexión VPN. Error 691: nombre de usuario o contraseña incorrectos.",
                            "Su contraseña ha caducado. Debe cambiarla para continuar."] if es
                           else ["Access denied. You do not have permission to access this resource. Error 403.", "The VPN connection could not be established. Error 691: wrong username or password.",
                                 "Your password has expired. You must change it to continue."])
            _dialogo(img, rng, rng.choice(["Acceso" if es else "Access", "VPN", "Windows Security"]), m, ["Aceptar"] if es else ["OK"], rng.choice(["error", "aviso"]))
    if rng.random() < 0.25:
        img = img.rotate(rng.uniform(-3, 3), expand=True, fillcolor=(25, 25, 30))
    if rng.random() < 0.3:
        img = img.filter(ImageFilter.GaussianBlur(rng.uniform(0.4, 1.0)))
    return img


def cmd_capturas(args):
    rng = random.Random(SEED + 7)
    for cat in ("error_software", "acceso_credenciales"):
        destino = os.path.join(DIR_IMG, cat)
        os.makedirs(destino, exist_ok=True)
        for k in range(args.n):
            _crear_captura(cat, k, rng).convert("RGB").save(os.path.join(destino, "gen_%04d.jpg" % (k + 1)), quality=rng.randint(75, 95))
        print("%s: %d capturas sinteticas creadas en %s" % (cat, args.n, destino))
    print("Los archivos gen_XXXX.jpg se marcan como sinteticos en el informe. Puedes mezclar tambien capturas reales.")



# ============================================================================= CALIDAD DE ETIQUETAS Y CASOS REALES
GUIA_ETIQUETADO = """GUIA DE ETIQUETADO (para los dos anotadores)

1) CATEGORIA: elige UNA de estas 11 (usa el identificador exacto):
%s

   Si el texto es vago, decide mirando la imagen. Si texto e imagen apuntan a categorias distintas, elige la que mejor describe el problema
   principal del ticket y anotalo (esos casos son los mas dificiles).

2) PRIORIDAD (matriz impacto x urgencia, estilo ITIL):
   impacto 1 = afecta a una persona con servicio de bajo impacto; impacto 2 = afecta a varias personas o a un servicio importante;
   impacto 3 = afecta a toda la sede o a infraestructura critica (red, energia, climatizacion, servidores).
   urgencia 1 = el texto indica que no es urgente; 2 = sin indicacion; 3 = urgente / critico / no puedo trabajar.
   Alta si impacto + urgencia >= 5; Media si = 4; Baja si <= 3.

3) Trabajen de forma INDEPENDIENTE (sin consultar al otro anotador). El acuerdo se mide despues con Cohen kappa.
"""


def cmd_validacion(args):
    import pandas as pd
    if not os.path.exists(CSV_OUT):
        print("Primero ejecuta:  python dataset_tools.py construir")
        return
    df = pd.read_csv(CSV_OUT, encoding="utf-8-sig")
    base = df[df["tipo_ticket"] != "conflicto"]
    n_cat = max(1, args.n // len(CATS))
    partes = [g.sample(min(len(g), n_cat), random_state=SEED) for _, g in base.groupby("categoria_final")]
    muestra = pd.concat(partes).sample(frac=1, random_state=SEED).reset_index(drop=True)
    for k in (1, 2):
        out = muestra[["id_ticket", "texto", "imagen"]].copy()
        out["categoria_anotador%d" % k] = ""
        out["prioridad_anotador%d" % k] = ""
        out.to_csv(os.path.join(RAIZ, "muestra_anotador%d.csv" % k), index=False, encoding="utf-8-sig")
    muestra[["id_ticket", "categoria_final", "prioridad", "area"]].to_csv(os.path.join(RAIZ, "muestra_clave.csv"), index=False, encoding="utf-8-sig")
    lista = "\n".join("   - %s: %s" % (c, CATEGORIAS[c]["nombre"]) for c in CATS)
    with open(os.path.join(RAIZ, "guia_etiquetado.txt"), "w", encoding="utf-8") as f:
        f.write(GUIA_ETIQUETADO % lista)
    print("Se crearon en %s/:" % RAIZ)
    print("  muestra_anotador1.csv y muestra_anotador2.csv  (%d tickets; cada anotador completa SUS columnas, sin ver las etiquetas)" % len(muestra))
    print("  guia_etiquetado.txt                            (criterios que ambos deben seguir)")
    print("  muestra_clave.csv                              (etiquetas del dataset; NO se la muestres a los anotadores)")
    print("Cuando ambos terminen, ejecuta:  python dataset_tools.py unir")


def cmd_unir(_):
    import pandas as pd
    a1 = pd.read_csv(os.path.join(RAIZ, "muestra_anotador1.csv"), encoding="utf-8-sig")
    a2 = pd.read_csv(os.path.join(RAIZ, "muestra_anotador2.csv"), encoding="utf-8-sig")
    clave = pd.read_csv(os.path.join(RAIZ, "muestra_clave.csv"), encoding="utf-8-sig")
    m = a1.merge(a2[["id_ticket", "categoria_anotador2", "prioridad_anotador2"]], on="id_ticket").merge(clave, on="id_ticket")
    vacias = int(m["categoria_anotador1"].isna().sum() + m["categoria_anotador2"].isna().sum())
    if vacias:
        print("AVISO: hay %d celdas de categoria sin completar; se ignoran esas filas al calcular el acuerdo." % vacias)
    m.to_csv(os.path.join(RAIZ, "muestra_validada.csv"), index=False, encoding="utf-8-sig")
    print("Listo: %s  (subelo a Colab junto al dataset para calcular Cohen kappa)" % os.path.join(RAIZ, "muestra_validada.csv"))


CASOS_REALES = [
    # texto, sugerencia de foto, categoria esperada, tipo de caso
    ("se fue la luz y el equipito pita sin parar", "foto del UPS con luz o alarma", "energia_ups", "jerga"),
    ("el aire de la sala tecnica no enfria, hace calor", "foto de una unidad de aire acondicionado (de lejos, mala luz)", "climatizacion_hvac", "foto de baja calidad"),
    ("no funciona", "foto de una impresora con luz de error", "perifericos_impresoras", "texto incompleto"),
    ("ayuda urgente por favor", "foto de una pantalla con mensaje de error de Windows", "error_software", "texto incompleto"),
    ("mi laptop esta lenta y ademas no puedo imprimir", "foto de la laptop", "equipo_computo", "varios problemas"),
    ("olvide mi clave del sistema", "foto de un rack de servidores", "CONFLICTO", "texto y foto contradictorios"),
    ("el monitor parpadea", "foto de un teclado", "CONFLICTO", "texto y foto contradictorios"),
    ("no hay internet en todo el piso 2", "foto de un switch con cables", "red_conectividad", "alcance amplio"),
    ("el servidor de archivos no responde y suena una alarma", "foto de un servidor con luz roja", "servidores_rack", "texto claro"),
    ("mi disco duro hace ruidos raros y se traba", "foto de un disco duro externo", "almacenamiento", "texto claro"),
    ("necesito reservar la sala de reuniones el viernes", "foto de una sala vacia", "otros_fuera_de_alcance", "fuera de alcance"),
    ("me aparece un mensaje rojo y no puedo seguir", "captura de un error en pantalla (tomada con el celular)", "error_software", "foto de baja calidad"),
    ("no me deja entrar a mi cuenta, dice bloqueada", "captura de cuenta bloqueada", "acceso_credenciales", "texto claro"),
    ("the printer is jammed again", "foto de una impresora con papel atascado", "perifericos_impresoras", "ingles"),
    ("laptop wont turn on after the update", "foto de laptop con pantalla negra", "equipo_computo", "ingles"),
    ("huele a quemado cerca del tablero", "foto de un tablero electrico", "energia_ups", "texto claro"),
    ("la regleta esta caliente y derretida", "foto de una regleta", "energia_ups", "texto claro"),
    ("el equipo de arriba gotea agua", "foto de una unidad de aire acondicionado", "climatizacion_hvac", "texto incompleto"),
    ("no prende", "foto de un monitor apagado", "pantalla_monitor", "texto incompleto"),
    ("se ve todo con rayas", "foto de un monitor con lineas", "pantalla_monitor", "texto incompleto"),
    ("el cable de red esta pelado", "foto de un cable de red danado", "red_conectividad", "texto claro"),
    ("el wifi se corta cada rato", "", "red_conectividad", "sin foto"),
    ("necesito acceso al sistema de rrhh", "", "acceso_credenciales", "sin foto"),
    ("falla en el aire acondicionado del data center, el equipo no enciende y huele a quemado", "foto de un equipo de aire acondicionado", "climatizacion_hvac", "ejemplo del profesor"),
    ("el rack tiene un cable suelto y una luz ambar", "foto de un rack", "servidores_rack", "foto con varios problemas"),
    ("mi pc se apaga sola y la pantalla tambien falla", "foto de una pc y un monitor juntos", "equipo_computo", "varios problemas"),
    ("sale pantalla azul", "foto de pantalla azul", "error_software", "texto claro"),
    ("no puedo guardar, dice que no hay espacio", "captura de disco lleno", "almacenamiento", "texto claro"),
    ("problema con la laptop", "foto de una laptop con pantalla rota", "pantalla_monitor", "ambiguo (decide la foto)"),
    ("mouse no responde", "foto de un teclado y mouse", "perifericos_impresoras", "texto claro"),
    ("la contrasena no entra aunque la escribo bien", "captura de contrasena incorrecta", "acceso_credenciales", "texto claro"),
    ("se cayo todo", "foto de una sala de servidores", "servidores_rack", "texto ambiguo"),
    ("hay un olor raro y el equipo hace ruido", "foto de un UPS", "energia_ups", "texto ambiguo"),
    ("pedido de material de oficina", "foto de una cocina o escritorio sin equipos", "otros_fuera_de_alcance", "fuera de alcance"),
    ("necesito que revisen esto", "foto muy oscura de un equipo", "equipo_computo", "foto de baja calidad"),
    ("la impresora no imprime pero tampoco prende la pc", "foto de una impresora", "perifericos_impresoras", "varios problemas"),
    ("el servidor esta caliente", "foto de un aire acondicionado", "CONFLICTO", "texto y foto contradictorios"),
    ("no puedo entrar al correo", "foto de un monitor apagado", "CONFLICTO", "texto y foto contradictorios"),
    ("revisar el disco", "foto de un disco duro", "almacenamiento", "texto incompleto"),
]


def cmd_reales(_):
    import pandas as pd
    filas = [{"texto": t, "imagen": "", "categoria": c, "tipo_caso": tipo, "sugerencia_de_foto": f} for t, f, c, tipo in CASOS_REALES]
    ruta = os.path.join(RAIZ, "plantilla_tickets_reales.csv")
    os.makedirs(RAIZ, exist_ok=True)
    pd.DataFrame(filas).to_csv(ruta, index=False, encoding="utf-8-sig")
    print("Se creo %s con %d casos dificiles." % (ruta, len(filas)))
    print("Que hacer:")
    print("  1) Toma tus propias fotos con el celular (segun la columna sugerencia_de_foto) y guardalas con un nombre corto, por ejemplo real01.jpg")
    print("  2) Escribe ese nombre en la columna 'imagen' (deja vacio si el caso es sin foto).")
    print("  3) Cambia el texto o la categoria si tu foto es distinta. Usa categoria CONFLICTO cuando texto y foto se contradicen.")
    print("  4) Guarda el archivo como tickets_reales.csv y subelo a Colab junto con las fotos (NO las uses para entrenar).")



def main():
    ap = argparse.ArgumentParser(description="Herramientas del dataset multimodal de incidentes de TI")
    sub = ap.add_subparsers(dest="cmd", required=True)
    d = sub.add_parser("descargar", help="descarga imagenes de internet por categoria")
    d.add_argument("--por-categoria", type=int, default=120)
    d.add_argument("--solo", default="", help="categorias separadas por coma")
    d.add_argument("--pausa", type=int, default=8, help="segundos de espera entre consultas")
    d.add_argument("--espera", type=int, default=45, help="segundos de espera antes de reintentar una consulta vacia")
    d.add_argument("--offset", type=int, default=0, help="saltar los primeros N resultados de cada consulta (para segunda pasada)")
    d.add_argument("--licencia-libre", action="store_true", help="filtra por imagenes de uso no comercial")
    c = sub.add_parser("capturas", help="genera capturas sinteticas (errores y logins) sin tomar capturas a mano")
    c.add_argument("--n", type=int, default=100)
    wk = sub.add_parser("wikimedia", help="descarga fotos de Wikimedia Commons (API oficial, licencias libres)")
    wk.add_argument("--por-categoria", type=int, default=90)
    wk.add_argument("--solo", default="")
    wk.add_argument("--pausa", type=float, default=1.0)
    wk.add_argument("--offset", type=int, default=0)
    v = sub.add_parser("validacion", help="genera la muestra para que 2 personas etiqueten de forma independiente (calidad de etiquetas)")
    v.add_argument("--n", type=int, default=100)
    sub.add_parser("unir", help="une las etiquetas de los 2 anotadores y calcula la base para Cohen kappa")
    sub.add_parser("reales", help="crea la plantilla de 40 casos dificiles para la prueba final con tickets reales")
    sub.add_parser("revisar", help="cuenta imagenes por categoria")
    sub.add_parser("construir", help="limpia imagenes y genera tickets.csv")
    a = ap.parse_args()
    {"descargar": cmd_descargar, "capturas": cmd_capturas, "wikimedia": cmd_wikimedia, "revisar": cmd_revisar, "construir": cmd_construir,
     "validacion": cmd_validacion, "unir": cmd_unir, "reales": cmd_reales}[a.cmd](a)


if __name__ == "__main__":
    main()
