"""
Estilo común de las figuras (memoria, guía y README): colores, tipografía y piezas de dibujo en SVG.

Reglas del estilo, y de dónde salen:
  - un color por tipo de pieza (datos gris, difuso azul, físico verde, calibración naranja), siempre acompañado de texto (C4, IBM, Okabe-Ito);
  - dentro de lo difuso, los términos ordenados (bajo, medio, alto) son tres tonos del mismo azul, legibles también en blanco y negro;
  - el texto va siempre en tinta, nunca en el color de la serie; contraste de al menos 4,5:1 (WCAG 1.4.3) y de 3:1 en los trazos que informan (WCAG 1.4.11);
  - rejilla de 8 px, bordes finos, conectores en ángulo recto (IBM technical diagrams);
  - sin título dentro de la imagen cuando el documento ya pone pie (Urban Institute, Google), y con título cuando se ve suelta (C4);
  - rótulos pegados a lo que nombran en lugar de leyendas lejanas (Datawrapper).
La paleta está validada para daltonismo en claro y en oscuro.
"""
import base64
import io
import os
import struct
from xml.sax.saxutils import escape

from fontTools import subset
from fontTools.ttLib import TTFont
from fontTools.varLib import instancer

TEMAS = {
    "claro": dict(
        fondo="#ffffff", tarjeta="#ffffff", borde="#d0d7de", tinta="#1f2328", tinta2="#59636e", tinta3="#6e7781",
        rejilla="#e8ecf0", eje="#afb8c1", conector="#6e7781",
        datos="#6e7781", difuso="#2a78d6", fisico="#1baf7a", calib="#eb6834",
        s1="#2a78d6", s2="#eb6834", s3="#1baf7a",
        ordinal=("#86b6ef", "#3987e5", "#1c5cab", "#104281"), terminos=("#86b6ef", "#3987e5", "#104281"),
        fuego=("#f2a57a", "#e0702f", "#b04a10", "#6f2c06"),
        tinte_datos="#f4f6f8", tinte_difuso="#eef5fd", tinte_fisico="#eaf7f2", tinte_calib="#fdf1ea",
        aviso="#fab219", serio="#ec835a",
    ),
    "oscuro": dict(
        fondo="#0d1117", tarjeta="#151b23", borde="#3d444d", tinta="#f0f6fc", tinta2="#aeb6bf", tinta3="#8b949e",
        rejilla="#262c36", eje="#4a525c", conector="#8b949e",
        datos="#8b949e", difuso="#3987e5", fisico="#199e70", calib="#d95926",
        s1="#3987e5", s2="#d95926", s3="#199e70",
        ordinal=("#256abf", "#4b8fe0", "#7db1ee", "#b5d3f8"), terminos=("#2a6fc4", "#5598e7", "#a8ccf6"),
        fuego=("#6f2c06", "#b04a10", "#e0702f", "#f2a57a"),
        tinte_datos="#1c222a", tinte_difuso="#132438", tinte_fisico="#102a23", tinte_calib="#2d1d15",
        aviso="#fab219", serio="#ec835a",
    ),
}

FAMILIA = "FiguraSans"
_RUTAS_FUENTE = ("/usr/share/fonts/truetype/ubuntu/UbuntuSans[wdth,wght].ttf",)
PESOS = (400, 600, 700)


ESCALA = 1.0     # factor del cuerpo de letra; baja con la fuente de reserva, que es más ancha


def _cargar_fuentes():
    """Instancias estáticas (400, 600, 700) de Ubuntu Sans; si no está, la DejaVu Sans que trae matplotlib."""
    global ESCALA
    for ruta in _RUTAS_FUENTE:
        if os.path.exists(ruta):
            return {p: instancer.instantiateVariableFont(TTFont(ruta), {"wght": p, "wdth": 100}) for p in PESOS}
    import matplotlib
    ESCALA = 0.875
    base = os.path.join(os.path.dirname(matplotlib.__file__), "mpl-data", "fonts", "ttf")
    normal, negrita = (os.path.join(base, f) for f in ("DejaVuSans.ttf", "DejaVuSans-Bold.ttf"))
    return {400: TTFont(normal), 600: TTFont(negrita), 700: TTFont(negrita)}


_FUENTES = None


def fuentes():
    global _FUENTES
    if _FUENTES is None:
        _FUENTES = _cargar_fuentes()
    return _FUENTES


def ancho_texto(texto, tam, peso=400):
    """Anchura aproximada en px (sin kerning), para encajar rótulos sin que se salgan."""
    f = fuentes()[peso]
    cmap, hmtx, upm = f.getBestCmap(), f["hmtx"], f["head"].unitsPerEm
    return sum(hmtx[cmap.get(ord(ch), ".notdef")][0] for ch in texto) * tam * ESCALA / upm


def num(v, dec=None):
    """Número en formato español: coma decimal, punto de millares y signo menos tipográfico."""
    if dec is None:     # los decimales justos, dos como mucho
        dec = next((d for d in (0, 1) if abs(v * 10 ** d - round(v * 10 ** d)) < 1e-7), 2)
    s = f"{v:,.{dec}f}"
    if s.startswith("-") and set(s) <= set("-0.,"):
        s = s[1:]
    return s.replace(",", "·").replace(".", ",").replace("·", ".").replace("-", "−")


class Lienzo:
    def __init__(self, ancho, alto, tema="claro"):
        self.ancho, self.alto = ancho, alto
        self.t = TEMAS[tema]
        self.partes = []
        self.letras = {p: set() for p in PESOS}
        fuentes()       # fija ESCALA antes de escribir el primer texto

    # ------------------------------------------------------------ primitivas
    def rect(self, x, y, w, h, fill="none", stroke="none", sw=1, r=0, extra=""):
        self.partes.append(f'<rect x="{x:.1f}" y="{y:.1f}" width="{w:.1f}" height="{h:.1f}" rx="{r}" fill="{fill}" '
                           f'stroke="{stroke}" stroke-width="{sw}" {extra}/>')

    def linea(self, x1, y1, x2, y2, stroke, sw=1, extra=""):
        self.partes.append(f'<line x1="{x1:.1f}" y1="{y1:.1f}" x2="{x2:.1f}" y2="{y2:.1f}" stroke="{stroke}" stroke-width="{sw}" {extra}/>')

    def trazo(self, d, stroke="none", sw=1, fill="none", extra=""):
        self.partes.append(f'<path d="{d}" fill="{fill}" stroke="{stroke}" stroke-width="{sw}" stroke-linejoin="round" stroke-linecap="round" {extra}/>')

    def polilinea(self, puntos, stroke, sw=2, extra=""):
        self.trazo("M" + " L".join(f"{x:.1f},{y:.1f}" for x, y in puntos), stroke=stroke, sw=sw, extra=extra)

    def poligono(self, puntos, fill, stroke="none", sw=1, extra=""):
        self.trazo("M" + " L".join(f"{x:.1f},{y:.1f}" for x, y in puntos) + " Z", stroke=stroke, sw=sw, fill=fill, extra=extra)

    def circulo(self, cx, cy, r, fill, stroke="none", sw=1):
        self.partes.append(f'<circle cx="{cx:.1f}" cy="{cy:.1f}" r="{r}" fill="{fill}" stroke="{stroke}" stroke-width="{sw}"/>')

    def texto(self, x, y, s, tam=16, peso=400, color=None, ancla="start", halo=None, extra=""):
        """y es la línea base. halo: color de un contorno bajo las letras, para texto sobre trazos o rellenos."""
        color = color or self.t["tinta"]
        self.letras[peso].update(s)
        borde = f'stroke="{halo}" stroke-width="4" stroke-linejoin="round" paint-order="stroke" ' if halo else ""
        self.partes.append(f'<text x="{x:.1f}" y="{y:.1f}" font-size="{tam * ESCALA:g}" font-weight="{peso}" fill="{color}" text-anchor="{ancla}" {borde}{extra}>{escape(s)}</text>')

    def tramos(self, x, y, trozos, tam=16, ancla="start", extra=""):
        """Un renglón con trozos de distinto peso o color: [(texto, peso, color), ...]."""
        total = sum(ancho_texto(s, tam, p) for s, p, _ in trozos)
        x0 = x - (total / 2 if ancla == "middle" else total if ancla == "end" else 0)
        hijos = []
        for s, p, c in trozos:
            self.letras[p].update(s)
            hijos.append(f'<tspan font-weight="{p}" fill="{c or self.t["tinta"]}">{escape(s)}</tspan>')
        self.partes.append(f'<text x="{x0:.1f}" y="{y:.1f}" font-size="{tam * ESCALA:g}" xml:space="preserve" {extra}>{"".join(hijos)}</text>')
        return total

    # ------------------------------------------------------------ piezas del diagrama
    def tarjeta(self, x, y, w, h, rol, discontinua=False, relleno=None):
        """Caja con barra lateral del color de su tipo."""
        t = self.t
        extra = 'stroke-dasharray="6 5"' if discontinua else ""
        self.rect(x, y, w, h, fill=relleno or t["tarjeta"], stroke=t["borde"], sw=1.25, r=10, extra=extra)
        recorte = f"r{len(self.partes)}"
        self.partes.append(f'<clipPath id="{recorte}"><rect x="{x - .6:.1f}" y="{y - .6:.1f}" width="{w + 1.2:.1f}" height="{h + 1.2:.1f}" rx="10.6"/></clipPath>')
        self.rect(x - .6, y - .6, 7, h + 1.2, fill=t[rol], extra=f'clip-path="url(#{recorte})"')

    def flecha(self, puntos, color=None, sw=1.8, radio=8, punta=True, extra=""):
        """Conector en tramos rectos con esquinas redondeadas y punta al final."""
        color = color or self.t["conector"]
        pts = [tuple(map(float, p)) for p in puntos]
        fin, previo = pts[-1], pts[-2]
        dx, dy = fin[0] - previo[0], fin[1] - previo[1]
        largo = (dx * dx + dy * dy) ** 0.5 or 1.0
        ux, uy = dx / largo, dy / largo
        if punta:
            pts[-1] = (fin[0] - ux * 7, fin[1] - uy * 7)
        d = f"M{pts[0][0]:.1f},{pts[0][1]:.1f}"
        for i in range(1, len(pts) - 1):
            a, b, c = pts[i - 1], pts[i], pts[i + 1]
            l1 = ((b[0] - a[0]) ** 2 + (b[1] - a[1]) ** 2) ** 0.5 or 1.0
            l2 = ((c[0] - b[0]) ** 2 + (c[1] - b[1]) ** 2) ** 0.5 or 1.0
            r = min(radio, l1 / 2, l2 / 2)
            p1 = (b[0] - (b[0] - a[0]) / l1 * r, b[1] - (b[1] - a[1]) / l1 * r)
            p2 = (b[0] + (c[0] - b[0]) / l2 * r, b[1] + (c[1] - b[1]) / l2 * r)
            d += f" L{p1[0]:.1f},{p1[1]:.1f} Q{b[0]:.1f},{b[1]:.1f} {p2[0]:.1f},{p2[1]:.1f}"
        d += f" L{pts[-1][0]:.1f},{pts[-1][1]:.1f}"
        self.trazo(d, stroke=color, sw=sw, extra=extra)
        if punta:
            px, py = -uy, ux
            self.poligono([fin, (fin[0] - ux * 10 + px * 5, fin[1] - uy * 10 + py * 5), (fin[0] - ux * 10 - px * 5, fin[1] - uy * 10 - py * 5)], fill=color)

    def imagen(self, x, y, w, h, ruta, desde=0, r=10):
        """PNG incrustado a todo el ancho de la caja, con esquinas redondeadas; `desde` es la fila del original donde empieza el recorte."""
        with open(ruta, "rb") as f:
            datos = f.read()
        ancho, alto = struct.unpack(">II", datos[16:24])
        recorte = f"i{len(self.partes)}"
        self.partes.append(f'<clipPath id="{recorte}"><rect x="{x:.1f}" y="{y:.1f}" width="{w:.1f}" height="{h:.1f}" rx="{r}"/></clipPath>')
        self.partes.append(f'<g clip-path="url(#{recorte})"><svg x="{x:.1f}" y="{y:.1f}" width="{w:.1f}" height="{h:.1f}" '
                           f'viewBox="0 {desde} {ancho} {h * ancho / w:.0f}" preserveAspectRatio="xMidYMin slice">'
                           f'<image width="{ancho}" height="{alto}" href="data:image/png;base64,{base64.b64encode(datos).decode()}"/></svg></g>')
        self.rect(x, y, w, h, stroke=self.t["borde"], sw=1.25, r=r)

    def insignia(self, cx, cy, n, r=11, tam=14):
        """Número que remite al paso de calibración."""
        self.circulo(cx, cy, r, fill=self.t["calib"], stroke=self.t["fondo"], sw=2)
        self.texto(cx, cy + tam * 0.36, str(n), tam=tam, peso=700, color="#ffffff", ancla="middle")

    # ------------------------------------------------------------ salida
    def _caras(self):
        caras = []
        for peso, letras in self.letras.items():
            if not letras:
                continue
            f = io.BytesIO()
            fuentes()[peso].save(f)
            f.seek(0)
            fuente = TTFont(f)
            opciones = subset.Options()
            opciones.flavor = "woff"
            opciones.layout_features = ["kern"]
            opciones.name_IDs = []
            opciones.drop_tables.append("FFTM")      # fecha de FontForge en la DejaVu
            s = subset.Subsetter(opciones)
            s.populate(text="".join(sorted(letras)) + " ")
            s.subset(fuente)
            salida = io.BytesIO()
            fuente.flavor = "woff"
            fuente.save(salida)
            caras.append(f"@font-face{{font-family:'{FAMILIA}';font-weight:{peso};"
                         f"src:url(data:font/woff;base64,{base64.b64encode(salida.getvalue()).decode()}) format('woff')}}")
        return "".join(caras)

    def svg(self, titulo=""):
        return (f'<svg xmlns="http://www.w3.org/2000/svg" width="{self.ancho}" height="{self.alto}" viewBox="0 0 {self.ancho} {self.alto}" '
                f'role="img" aria-label="{escape(titulo)}">'
                f"<style>{self._caras()}text{{font-family:'{FAMILIA}',sans-serif}}</style>"
                f'<rect width="100%" height="100%" fill="{self.t["fondo"]}"/>' + "".join(self.partes) + "</svg>\n")


class Ejes:
    """Rectángulo de dibujo con escalas lineales. (x, y) es la esquina superior izquierda."""

    def __init__(self, lienzo, x, y, w, h, xlim, ylim=(0.0, 1.0)):
        self.L, self.x, self.y, self.w, self.h = lienzo, x, y, w, h
        self.xlim, self.ylim = xlim, ylim

    def X(self, v):
        return self.x + (v - self.xlim[0]) / (self.xlim[1] - self.xlim[0]) * self.w

    def Y(self, v):
        return self.y + self.h - (v - self.ylim[0]) / (self.ylim[1] - self.ylim[0]) * self.h

    def puntos(self, xs, ys):
        pares = [(float(a), float(b)) for a, b in zip(xs, ys) if self.xlim[0] - 1e-9 <= a <= self.xlim[1] + 1e-9]
        # se quitan los puntos intermedios de los tramos rectos
        limpio = pares[:1]
        for i in range(1, len(pares) - 1):
            (ax, ay), (bx, by), (cx, cy) = limpio[-1], pares[i], pares[i + 1]
            if abs((by - ay) * (cx - ax) - (cy - ay) * (bx - ax)) > 1e-9:
                limpio.append((bx, by))
        limpio += pares[-1:]
        return [(self.X(a), self.Y(b)) for a, b in limpio]

    def curva(self, xs, ys, color, sw=2, extra="", sin_ceros=False):
        """sin_ceros: no se dibuja el tramo en que la función vale 0, donde solo debe verse el eje."""
        trozos = [(list(xs), list(ys))]
        if sin_ceros:
            n = len(ys)
            junto = [ys[i] > 1e-9 or (i > 0 and ys[i - 1] > 1e-9) or (i < n - 1 and ys[i + 1] > 1e-9) for i in range(n)]
            trozos, actual = [], []
            for i in range(n + 1):
                if i < n and junto[i]:
                    actual.append(i)
                elif actual:
                    trozos.append(([xs[j] for j in actual], [ys[j] for j in actual]))
                    actual = []
        for a, b in trozos:
            pts = self.puntos(a, b)
            if len(pts) > 1:
                self.L.polilinea(pts, color, sw=sw, extra=extra)

    def area(self, xs, ys, color, opacidad=0.14):
        pts = self.puntos(xs, ys)
        self.L.poligono([(pts[0][0], self.Y(self.ylim[0]))] + pts + [(pts[-1][0], self.Y(self.ylim[0]))], fill=color, extra=f'fill-opacity="{opacidad}"')

    def base(self, color=None, sw=1.2):
        self.L.linea(self.x, self.y + self.h, self.x + self.w, self.y + self.h, color or self.L.t["eje"], sw)

    def marcas_x(self, valores, tam=14, textos=None, largo=4, color=None):
        t = self.L.t
        for i, v in enumerate(valores):
            self.L.linea(self.X(v), self.y + self.h, self.X(v), self.y + self.h + largo, t["eje"], 1)
            self.L.texto(self.X(v), self.y + self.h + largo + tam, textos[i] if textos else num(v), tam=tam, color=color or t["tinta2"], ancla="middle")

    def marcas_y(self, valores, tam=14, textos=None, rejilla=True):
        t = self.L.t
        for i, v in enumerate(valores):
            if rejilla and v != self.ylim[0]:
                self.L.linea(self.x, self.Y(v), self.x + self.w, self.Y(v), t["rejilla"], 1)
            self.L.texto(self.x - 7, self.Y(v) + tam * 0.34, textos[i] if textos else num(v), tam=tam, color=t["tinta2"], ancla="end")
