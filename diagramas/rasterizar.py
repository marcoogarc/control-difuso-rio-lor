"""
Convierte a PNG los SVG de las figuras con Chromium (Playwright) y avisa de rótulos que se pisan o se salen del lienzo.

    python diagramas/rasterizar.py diagramas/salida/*.svg
"""
import os
import re
import sys

from playwright.sync_api import sync_playwright

ANCHO_PNG = {"movil": 1200, "otro": 2000}      # píxeles de salida

REVISION = """
() => {
  const svg = document.querySelector('svg');
  const W = svg.viewBox.baseVal.width, H = svg.viewBox.baseVal.height;
  const caja = t => {                       // caja del rótulo ya girado, si lleva transform
    const b = t.getBBox(), y = b.y + b.height * .16, h = b.height * .68, m = t.transform.baseVal.consolidate();
    if (!m) return {s: t.textContent, x: b.x, y, w: b.width, h};
    const p = [[b.x, y], [b.x + b.width, y], [b.x, y + h], [b.x + b.width, y + h]].map(([px, py]) => new DOMPoint(px, py).matrixTransform(m.matrix));
    const xs = p.map(q => q.x), ys = p.map(q => q.y);
    return {s: t.textContent, x: Math.min(...xs), y: Math.min(...ys), w: Math.max(...xs) - Math.min(...xs), h: Math.max(...ys) - Math.min(...ys)};
  };
  const textos = [...svg.querySelectorAll('text')].map(caja);
  const fuera = textos.filter(t => t.x < 0 || t.y < 0 || t.x + t.w > W || t.y + t.h > H).map(t => t.s);
  const pisados = [];
  for (let i = 0; i < textos.length; i++) for (let j = i + 1; j < textos.length; j++) {
    const a = textos[i], b = textos[j];
    const dx = Math.min(a.x + a.w, b.x + b.w) - Math.max(a.x, b.x), dy = Math.min(a.y + a.h, b.y + b.h) - Math.max(a.y, b.y);
    if (dx > 1 && dy > 1) pisados.push(`«${a.s}» / «${b.s}»`);
  }
  return {fuera, pisados, W, H, fuente: document.fonts.check("16px FiguraSans")};
}
"""


def comprimir(ruta):
    """Paleta de 256 colores sin tramado: el mismo aspecto en estas figuras con menos de la mitad de peso."""
    from PIL import Image
    Image.open(ruta).convert("RGB").quantize(colors=256, method=Image.Quantize.MEDIANCUT, dither=Image.Dither.NONE).save(ruta, optimize=True)


def rasterizar(rutas, ancho=None, carpeta=None):
    salidas = []
    with sync_playwright() as p:
        nav = p.chromium.launch()
        for ruta in rutas:
            with open(ruta, encoding="utf-8") as f:
                svg = f.read()
            w, h = (float(v) for v in re.search(r'<svg[^>]*width="([\d.]+)" height="([\d.]+)"', svg).groups())
            destino = ancho or ANCHO_PNG["movil" if "movil" in os.path.basename(ruta) else "otro"]
            pg = nav.new_page(viewport={"width": int(w), "height": int(h)}, device_scale_factor=destino / w)
            pg.set_content(f'<html><body style="margin:0">{svg}</body></html>')
            pg.evaluate("document.fonts.ready")
            pg.wait_for_timeout(1200 if "<image " in svg else 150)      # las capturas incrustadas tardan en pintarse
            r = pg.evaluate(REVISION)
            salida = os.path.join(carpeta or os.path.dirname(ruta), os.path.splitext(os.path.basename(ruta))[0] + ".png")
            pg.screenshot(path=salida, clip={"x": 0, "y": 0, "width": w, "height": h})
            pg.close()
            comprimir(salida)
            salidas.append(salida)
            avisos = ([f"fuera del lienzo: {r['fuera']}"] if r["fuera"] else []) + ([f"se pisan: {r['pisados'][:8]}"] if r["pisados"] else []) \
                + ([] if r["fuente"] else ["no se cargó la fuente incrustada"])
            print(f"  {os.path.basename(salida)}  {int(w)}x{int(h)}  " + ("; ".join(avisos) or "sin avisos"))
        nav.close()
    return salidas


if __name__ == "__main__":
    rasterizar(sys.argv[1:])
