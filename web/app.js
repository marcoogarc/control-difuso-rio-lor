"use strict";
/* Interfaz única del proyecto (ver app.py). Sin dependencias salvo Plotly, que sirve el propio servidor.
   Reglas de gráficas: un solo eje por gráfica (paneles apilados con el mismo tiempo), líneas de 2 px, rejilla en hairline,
   texto en tintas (nunca en el color de la serie), leyenda siempre, vista en tabla, estados con icono + texto. */
const $ = (id) => document.getElementById(id);
const tok = (v) => getComputedStyle(document.documentElement).getPropertyValue(v).trim();
const NOMBRES = { debil: "débil", moderada: "moderada", fuerte: "fuerte", seca: "seca", humeda: "húmeda", saturada: "saturada", bajo: "bajo", medio: "medio", alto: "alto",
                  muy_alto: "muy alto", bajando: "bajando", estable: "estable", subiendo: "subiendo", lejos: "lejos", cerca: "cerca", superado: "superado" };
const nom = (t) => NOMBRES[t] || t;
const f = (x, d = 1) => (x === null || x === undefined || Number.isNaN(x)) ? "—" : Number(x).toFixed(d).replace(".", ",");
const pct = (x, d = 0) => f(100 * x, d) + "\u00a0%";
const cargado = {}, repintores = {};
const DIAS = ["dom", "lun", "mar", "mié", "jue", "vie", "sáb"];

/* ---------------------------------------------------------------- iconos (forma + color + texto: un estado nunca va solo en color) */
const SVG = (d, extra = "") => `<svg viewBox="0 0 24 24" width="18" height="18" fill="none" stroke="currentColor" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round" ${extra}>${d}</svg>`;
const ICONO = {
  bueno: SVG('<circle cx="12" cy="12" r="9"/><path d="M8 12.5l2.7 2.7L16 9.5"/>'),
  aviso: SVG('<circle cx="12" cy="12" r="9"/><path d="M12 7.5v5.5M12 16.2v.1"/>'),
  serio: SVG('<path d="M12 3.5l9.5 16.5h-19z"/><path d="M12 10v4.5M12 17.2v.1"/>'),
  critico: SVG('<path d="M8.2 3h7.6L21 8.2v7.6L15.8 21H8.2L3 15.8V8.2z"/><path d="M12 7.5v5.5M12 16.2v.1"/>'),
  pico: SVG('<path d="M3 17l6-6 4 4 8-8"/><path d="M15 7h6v6"/>'),
  lluvia: SVG('<path d="M7 15a4 4 0 1 1 .8-7.9A5.5 5.5 0 0 1 18.5 9 3.6 3.6 0 0 1 18 15z"/><path d="M8 18.5l-1 2M12 18.5l-1 2M16 18.5l-1 2"/>'),
  escudo: SVG('<path d="M12 3l8 3v6c0 4.5-3.2 7.8-8 9-4.8-1.2-8-4.5-8-9V6z"/>'),
  reloj: SVG('<circle cx="12" cy="12" r="9"/><path d="M12 7v5l3 2"/>'),
};
const peq = (s) => s.replace('width="18" height="18"', 'width="14" height="14"');
const estadoHTML = (clase, texto) => `<span class="estado ${clase}">${ICONO[clase]}<span>${texto}</span></span>`;

/* ---------------------------------------------------------------- utilidades */
function error(msg) { const e = $("error"); e.textContent = msg; e.hidden = !msg; }
async function api(url, opciones) {
  const r = await fetch(url, opciones), j = await r.json();
  if (!r.ok || j.error) throw new Error(j.error || `Error ${r.status}`);
  return j;
}
const FUENTE = 'system-ui,-apple-system,"Segoe UI",Roboto,sans-serif';
const EJE = (extra = {}) => Object.assign({ gridcolor: tok("--rejilla"), gridwidth: 1, zeroline: false, linecolor: tok("--eje"), tickfont: { color: tok("--tenue"), size: 11 }, ticks: "", automargin: true }, extra);
const TITULO = (t) => ({ text: t, font: { size: 11, color: tok("--tenue") }, standoff: 6 });
function base(extra = {}) {
  return Object.assign({ separators: ",.", margin: { l: 52, r: 18, t: 28, b: 56 }, paper_bgcolor: "rgba(0,0,0,0)", plot_bgcolor: "rgba(0,0,0,0)", font: { family: FUENTE, color: tok("--tinta2"), size: 12 },
    legend: { orientation: "h", x: 0, y: -0.2, font: { color: tok("--tinta2"), size: 12 } }, hovermode: "x unified",
    hoverlabel: { bgcolor: tok("--superficie"), bordercolor: tok("--eje"), font: { color: tok("--tinta"), family: FUENTE, size: 12 } } }, extra);
}
const CONFIG = { displaylogo: false, responsive: true, modeBarButtonsToRemove: ["lasso2d", "select2d", "autoScale2d", "toggleSpikelines"] };
const dibuja = (id, trazas, layout, config = CONFIG) => Plotly.react(id, trazas, layout, config).then(() => requestAnimationFrame(() => { const el = $(id); if (el && el.offsetWidth) Plotly.Plots.resize(el); }));
const col = { s1: () => tok("--s1"), s2: () => tok("--s2"), s3: () => tok("--s3") };
const iso = (d) => `${d.getFullYear()}-${String(d.getMonth() + 1).padStart(2, "0")}-${String(d.getDate()).padStart(2, "0")} ${String(d.getHours()).padStart(2, "0")}:00`;

/* separadores de medianoche y nombre de cada día, como en las previsiones meteorológicas */
function marcasDias(fechas) {
  const d0 = new Date(fechas[0].replace(" ", "T")), d1 = new Date(fechas[fechas.length - 1].replace(" ", "T")), shapes = [], ann = [];
  for (let d = new Date(d0.getFullYear(), d0.getMonth(), d0.getDate()); d <= d1; d = new Date(d.getFullYear(), d.getMonth(), d.getDate() + 1)) {
    if (d > d0) shapes.push({ type: "line", xref: "x", yref: "paper", x0: iso(d), x1: iso(d), y0: 0, y1: 1, line: { color: tok("--eje"), width: 1 }, layer: "below" });
    const mediodia = new Date(d.getFullYear(), d.getMonth(), d.getDate(), 12);
    if (mediodia >= d0 && mediodia <= d1) ann.push({ xref: "x", yref: "paper", x: iso(mediodia), y: 1.03, text: `<b>${DIAS[d.getDay()]} ${d.getDate()}</b>`, showarrow: false, yanchor: "bottom", font: { size: 11.5, color: tok("--tinta") } });
  }
  return { shapes, ann };
}

/* hidrograma en dos paneles con el mismo eje de tiempo: lluvia arriba y caudal debajo (nunca dos ejes en la misma gráfica) */
function hidro(id, c) {
  const trazas = [], ancho = c.fechas ? 3600000 * 0.72 : 0.72;
  if (c.lluvia) trazas.push({ x: c.lluvia.x, y: c.lluvia.y, type: "bar", name: c.lluvia.nombre, xaxis: "x2", yaxis: "y2", marker: { color: tok("--lluvia") }, width: ancho, hovertemplate: "%{y:.1f} mm/h" });
  c.series.forEach((s) => trazas.push({ x: s.x, y: s.y, type: "scatter", mode: "lines", name: s.nombre, legendgroup: s.grupo || s.nombre, showlegend: s.leyenda !== false,
    line: { color: s.color, width: s.ancho || 2, dash: s.dash || "solid" }, opacity: s.op || 1, fill: s.fill ? "tozeroy" : "none", fillcolor: s.fill ? s.color + "1A" : undefined, hovertemplate: s.hover || "%{y:.2f} m³/s" }));
  const lluviaMax = c.lluvia ? Math.max(1, ...c.lluvia.y) : 1;
  dibuja(id, trazas, base({ margin: { l: 52, r: c.margenDer || 18, t: c.fechas ? 40 : 24, b: 62 },
    xaxis: EJE({ anchor: "y", domain: [0, 1], title: c.tituloX ? TITULO(c.tituloX) : undefined, tickformat: c.fechas ? "%H:%M" : undefined }),
    yaxis: EJE({ domain: c.lluvia ? [0, 0.7] : [0, 1], range: [0, c.ymax], title: TITULO("caudal · m³/s") }),
    xaxis2: EJE({ anchor: "y2", matches: "x", showticklabels: false, domain: [0, 1] }),
    yaxis2: EJE({ domain: [0.79, 1], range: [0, lluviaMax * 1.25], nticks: 3, title: TITULO("lluvia · mm/h") }),
    shapes: c.shapes || [], annotations: c.anotaciones || [] }));
}
function lineasNiveles(m3, umbrales, pico) {
  const shapes = [], ann = [], gris = tok("--tinta2");
  (m3 ? m3.niveles : []).forEach((e) => { if (pico >= 0.5 * e.caudal || e.ya_superado) {
    shapes.push({ type: "line", xref: "paper", yref: "y", x0: 0, x1: 1, y0: e.caudal, y1: e.caudal, line: { color: gris, width: 1, dash: "dot" } });
    ann.push({ xref: "paper", yref: "y", x: 0.002, y: e.caudal, text: `${e.nombre} · ${f(e.caudal, 0)} m³/s (no oficial)`, showarrow: false, xanchor: "left", yanchor: "bottom", bgcolor: tok("--superficie") + "D9", borderpad: 1, font: { size: 10.5, color: gris } }); } });
  const techo = Math.max(pico, ...Object.values(umbrales || {}).filter((v) => pico >= 0.5 * v));
  let previo = Infinity;
  for (let i = ann.length - 1; i >= 0; i--) { if (previo - ann[i].y < 0.08 * techo) ann.splice(i, 1); else previo = ann[i].y; }
  const cc = { Amarillo: tok("--aviso"), Naranja: tok("--serio"), Rojo: tok("--critico") };
  Object.entries(umbrales || {}).forEach(([n, v]) => { if (pico >= 0.5 * v) {
    shapes.push({ type: "line", xref: "paper", yref: "y", x0: 0, x1: 1, y0: v, y1: v, line: { color: cc[n], width: 2, dash: "dash" } });
    ann.push({ xref: "paper", yref: "y", x: 0.998, y: v, text: `Umbral oficial CHMS ${n} · ${v} m³/s`, showarrow: false, xanchor: "right", yanchor: "bottom", font: { size: 11, color: tok("--tinta") } }); } });
  return { shapes, ann };
}
function tablaVista(id, cab, filas) {
  $("t-" + id).innerHTML = `<table><thead><tr>${cab.map((c, i) => `<th class="${i ? "n" : ""}">${c}</th>`).join("")}</tr></thead><tbody>${filas.map((r) => `<tr>${r.map((c, i) => `<td class="${i ? "n" : ""}">${c}</td>`).join("")}</tr>`).join("")}</tbody></table>`;
}
document.querySelectorAll(".seg[data-vista]").forEach((s) => s.querySelectorAll("button").forEach((b) => b.addEventListener("click", () => {
  const id = s.dataset.vista, graf = b.dataset.v === "graf";
  s.querySelectorAll("button").forEach((x) => x.classList.toggle("on", x === b));
  $(id).hidden = !graf; $("t-" + id).hidden = graf;
  if (graf) setTimeout(() => Plotly.Plots.resize($(id)), 20);
})));

/* ---------------------------------------------------------------- pestañas y tema */
document.querySelectorAll("#pestanas button").forEach((b) => b.addEventListener("click", () => abrir(b.dataset.t)));
function abrir(t) {
  document.querySelectorAll("#pestanas button").forEach((b) => b.classList.toggle("activa", b.dataset.t === t));
  document.querySelectorAll(".pestana").forEach((s) => s.classList.toggle("activa", s.id === t));
  if (!cargado[t]) { cargado[t] = true; ({ ahora: iniAhora, simulador: iniSimulador, difuso: iniDifuso, validacion: iniValidacion, datos: iniDatos })[t]().catch((e) => error(e.message)); }
  else setTimeout(() => window.dispatchEvent(new Event("resize")), 30);
}
try { const g = localStorage.getItem("tema"); if (g) document.documentElement.dataset.theme = g; } catch (e) { /* sin almacenamiento: se usa el tema del sistema */ }
$("tema").addEventListener("click", () => {
  const oscuro = document.documentElement.dataset.theme ? document.documentElement.dataset.theme === "dark" : matchMedia("(prefers-color-scheme: dark)").matches;
  document.documentElement.dataset.theme = oscuro ? "light" : "dark";
  try { localStorage.setItem("tema", document.documentElement.dataset.theme); } catch (e) { /* sin almacenamiento */ }
  Object.values(repintores).forEach((fn) => fn());
});
window.addEventListener("error", (e) => error("Error en la página: " + e.message));

/* ---------------------------------------------------------------- piezas comunes */
const tarjeta = (t, v, d = "") => `<div class="tarjeta"><div class="t">${t}</div><div class="v">${v}</div><div class="d">${d}</div></div>`;
const CAT = { improbable: '<span class="chip">improbable</span>', posible: `<span class="chip posible">${peq(ICONO.aviso)}posible</span>`,
              probable: `<span class="chip probable">${peq(ICONO.serio)}probable</span>`, "en curso": `<span class="chip ya">${peq(ICONO.critico)}ya superado</span>` };
function estadoRio(m3, avisoChms) {
  if (avisoChms) return { clase: "critico", texto: `Aviso CHMS ${avisoChms}`, det: "El pico previsto supera un umbral oficial." };
  const m = m3.maximo;
  if (!m) return { clase: "bueno", texto: "Sin seguimiento activo", det: "Ningún nivel de referencia del Lor es probable en el horizonte." };
  const idx = m3.niveles.findIndex((n) => n.nombre === m.nombre), g = Math.max(m.grado_corto ?? 0, m.grado_largo ?? 0);
  if (m.cat === "en curso") return { clase: ["aviso", "serio", "critico"][idx] || "serio", texto: `${m.nombre}: el río ya supera ${f(m.caudal, 0)} m³/s`, det: "Nivel de seguimiento propio, no oficial." };
  if (m.cat === "probable") return { clase: "serio", texto: `${m.nombre} probable · ${pct(g)}`, det: `Probabilidad de cruzar ${f(m.caudal, 0)} m³/s.` };
  return { clase: "aviso", texto: `${m.nombre} posible · ${pct(g)}`, det: `Probabilidad de cruzar ${f(m.caudal, 0)} m³/s.` };
}
function tablaM3(m3, ventana = 48) {
  const filas = m3.niveles.map((e) => {
    if (e.ya_superado) return `<tr><td><b>${e.nombre}</b></td><td class="n">${f(e.caudal, 0)} m³/s</td><td>el ${100 - e.percentil} % de las horas</td><td class="n">—</td><td class="n">—</td><td class="n">—</td><td>${CAT["en curso"]}</td></tr>`;
    const largo = e.pico_largo === null ? "—" : `${f(e.pico_largo)} (${pct(e.r_largo)}) · <b>${pct(e.grado_largo)}</b>`;
    return `<tr><td><b>${e.nombre}</b></td><td class="n">${f(e.caudal, 0)} m³/s</td><td>el ${100 - e.percentil} % de las horas</td><td class="n">${f(e.pico_corto)} m³/s (${pct(e.r_corto)})</td>` +
           `<td class="n"><b>${pct(e.grado_corto)}</b></td><td class="n">${largo}</td><td>${CAT[e.cat]}</td></tr>`;
  }).join("");
  return `<div class="tabla-vista"><table><thead><tr><th>Nivel</th><th class="n">Caudal</th><th>Se supera</th><th class="n">Pico previsto en ${ventana} h (% del nivel)</th><th class="n">Prob. de cruzarlo en ${ventana} h</th>` +
         `<th class="n">Después: pico (% del nivel) · prob.</th><th>Categoría</th></tr></thead><tbody>${filas}</tbody></table></div>` +
         `<p class="nota">Niveles propios del Lor (percentiles 90, 95 y 99 del caudal horario de 2016-2026), <b>no oficiales</b>. La probabilidad la da un sistema difuso de una entrada (pico previsto / nivel), calibrado con 1.023 emisiones diarias de 2024-2026 hechas con previsiones reales: con el pico lejos del nivel el río casi nunca lo cruzó, con el pico cerca lo cruzó una de cada cinco veces y con el pico por encima, más de cuatro de cada cinco. Pasadas las 48 h la lluvia prevista pierde fiabilidad. «Posible» = al menos un 10 %; «probable» = al menos un 50 %.</p>`;
}

/* ---------------------------------------------------------------- 1 · AHORA */
let sondeo = null, ultimoAhora = null;
async function iniAhora() {
  $("btn-refrescar").addEventListener("click", async () => {
    try { const r = await api("/api/refrescar", { method: "POST", body: "{}" }); pintaRefresco(r); sondea(); } catch (e) { error(e.message); }
  });
  repintores.ahora = () => ultimoAhora && pintaAhora(ultimoAhora);
  await cargaAhora();
}
function pintaRefresco(r) {
  $("btn-refrescar").disabled = r.estado === "en curso";
  $("estado-refresco").textContent = r.estado === "en curso" ? "Leyendo el SAIH en segundo plano (1-3 min)…" : r.estado === "ok" ? "Actualizado" : r.estado === "error" ? "No se pudo actualizar: " + r.mensaje : "";
}
function sondea() {
  clearInterval(sondeo);
  sondeo = setInterval(async () => {
    try { const r = await api("/api/refresco"); pintaRefresco(r); if (r.estado !== "en curso") { clearInterval(sondeo); if (r.estado === "ok") await cargaAhora(); } } catch (e) { clearInterval(sondeo); error(e.message); }
  }, 3000);
}
async function cargaAhora() {
  const e = await api("/api/estado");
  $("ahora-sin").hidden = e.hay; $("ahora-cont").hidden = !e.hay;
  if (!e.hay) return;
  if (e.refresco && e.refresco.estado === "en curso") { pintaRefresco(e.refresco); sondea(); }
  ultimoAhora = e; pintaAhora(e);
}
function pintaAhora(e) {
  const camb = e.q24 !== null ? e.q0 - e.q24 : 0, flecha = camb > 0.3 ? "sube" : camb < -0.3 ? "baja" : "estable";
  $("hero-q").textContent = f(e.q0, 1);
  $("hero-tend").innerHTML = `<b>${flecha}</b> · ${camb >= 0 ? "+" : "−"}${f(Math.abs(camb))} m³/s en 24 h · dato del ${e.ultimo_dato.slice(8, 10)}/${e.ultimo_dato.slice(5, 7)} ${e.ultimo_dato.slice(11)}`;
  const st = estadoRio(e.m3, e.aviso_chms);
  $("hero-estado").innerHTML = estadoHTML(st.clase, st.texto); $("hero-estado-det").textContent = st.det;
  $("hero-datos").innerHTML =
    `<div class="mini">${ICONO.pico}<div><div class="mv">${f(e.pico.q)} m³/s</div><div class="ml">pico previsto · ${e.pico.cuando.slice(8, 10)}/${e.pico.cuando.slice(5, 7)} ${e.pico.cuando.slice(11)}</div></div></div>` +
    `<div class="mini">${ICONO.lluvia}<div><div class="mv">${f(e.lluvia_total)} mm</div><div class="ml">lluvia prevista en el horizonte</div></div></div>` +
    `<div class="mini">${ICONO.escudo}<div><div class="mv">${e.aviso_chms || "Ninguno"}</div><div class="ml">aviso oficial CHMS · amarillo desde ${e.umbrales_chms.Amarillo} m³/s</div></div></div>` +
    `<div class="mini">${ICONO.reloj}<div><div class="mv">${e.emitida.slice(11)}</div><div class="ml">${e.en_vivo === false ? `previsión guardada del ${e.emitida.slice(8, 10)}/${e.emitida.slice(5, 7)}` : `previsión emitida hace ${f(e.antiguedad_h, 1)} h`}</div></div></div>`;
  if (e.en_vivo === false) { $("btn-refrescar").hidden = true; $("estado-refresco").textContent = "Sin Playwright: datos archivados (instalación en el README)"; }
  // cifra en miniatura de las últimas 72 h
  const ox = e.observado.fecha, oy = e.observado.q;
  Plotly.react("g-spark", [{ x: ox, y: oy, mode: "lines", line: { color: tok("--tenue"), width: 2 }, hoverinfo: "skip" },
    { x: [ox[ox.length - 1]], y: [oy[oy.length - 1]], mode: "markers", marker: { color: tok("--s1"), size: 10, line: { color: tok("--superficie"), width: 2 } }, hoverinfo: "skip" }],
    { margin: { l: 2, r: 8, t: 6, b: 6 }, xaxis: { visible: false }, yaxis: { visible: false, rangemode: "tozero" }, paper_bgcolor: "rgba(0,0,0,0)", plot_bgcolor: "rgba(0,0,0,0)", showlegend: false }, { staticPlot: true, responsive: true });
  // hidrograma
  const pico = Math.max(e.pico.q, ...e.observado.q), L = lineasNiveles(e.m3, e.umbrales_chms, pico);
  const ymax = Math.max(pico * 1.18, 2, ...L.shapes.map((s) => s.y0 * 1.14));
  const series = e.anteriores.map((a, i) => ({ x: a.fecha, y: a.q, nombre: "Previsiones anteriores", grupo: "ant", leyenda: i === 0, color: col.s2(), ancho: 1.6, dash: "dot", op: 0.75 }));
  series.push({ x: e.prevision.fecha, y: e.prevision.q, nombre: "Previsión", color: col.s1(), ancho: 2.4 });
  series.push({ x: e.observado.fecha, y: e.observado.q, nombre: "Observado (SAIH)", color: tok("--tinta"), ancho: 3 });
  const dias = marcasDias(e.observado.fecha.concat(e.prevision.fecha).sort());
  const ult = e.observado.fecha[e.observado.fecha.length - 1], finP = e.prevision.fecha[e.prevision.fecha.length - 1];
  hidro("g-ahora", { fechas: true, series, ymax, margenDer: 58, lluvia: { x: e.prevision.fecha, y: e.prevision.lluvia, nombre: "Lluvia prevista (mm/h)" },
    shapes: dias.shapes.concat(L.shapes, [{ type: "line", xref: "x", yref: "paper", x0: ult, x1: ult, y0: 0, y1: 0.7, line: { color: tok("--tinta2"), width: 1.4, dash: "dot" } }]),
    anotaciones: dias.ann.concat(L.ann, [{ xref: "x", yref: "paper", x: ult, y: 0.7, text: "ahora", showarrow: false, yanchor: "bottom", xanchor: "center", font: { size: 11, color: tok("--tinta2") } },
      { xref: "x", yref: "y", x: finP, y: e.prevision.q[e.prevision.q.length - 1], text: "previsión", showarrow: false, xanchor: "left", xshift: 6, font: { size: 11.5, color: tok("--tinta2") } }]) });
  tablaVista("g-ahora", ["Fecha y hora (local)", "Caudal previsto (m³/s)", "Lluvia prevista (mm/h)"], e.prevision.fecha.map((d, i) => [d.slice(5), f(e.prevision.q[i], 2), f(e.prevision.lluvia[i], 2)]));
  $("ahora-m3").innerHTML = tablaM3(e.m3);
  const v = e.verificacion;
  $("ahora-verif").innerHTML = (v.filas.length
    ? `<div class="tabla-vista"><table><thead><tr><th>Nivel</th><th>Probabilidad dada</th><th class="n">Emisiones</th><th class="n">El río lo cruzó</th><th class="n">Frecuencia real</th><th class="n">Prob. media dada</th></tr></thead><tbody>${v.filas.map((r) => `<tr><td>${r[0]}</td><td>${r[1]}</td><td class="n">${r[2]}</td><td class="n">${r[3]}</td><td class="n">${r[4]}</td><td class="n">${r[5]}</td></tr>`).join("")}</tbody></table></div>`
    : '<p class="vacio">Aún no hay emisiones con 48 h de recorrido para comprobarlas. Cada actualización guarda sus probabilidades (como mucho una por hora) y esta tabla se irá llenando.</p>')
    + (v.pendientes ? `<p class="nota"><b>Pendientes de comprobar: ${v.pendientes}</b> ${v.pendientes === 1 ? "emisión guardada" : "emisiones guardadas"}, aún sin 48 h de recorrido; la primera se podrá comprobar desde el ${v.desde.slice(8, 10)}/${v.desde.slice(5, 7)} a las ${v.desde.slice(11)}.</p>` : "")
    + `<p class="nota">Compara, para las emisiones de hace más de 48 h, la probabilidad que se dio con la frecuencia con que el río cruzó el nivel. Las emisiones consecutivas se solapan: ${v.n} filas no son ${v.n} casos independientes. Solo se guarda una emisión cuando se actualiza (como mucho una por hora): si no se abre la aplicación, no se guarda ninguna.</p>`;
}

/* ---------------------------------------------------------------- difuso: definición común a las pestañas 2 y 3 */
let DEF = null;
async function definicion() { if (!DEF) DEF = await api("/api/difuso"); return DEF; }
const COLT = () => [col.s1(), col.s3(), col.s2()];                    // términos ordenados: azul (bajo), aqua (medio), naranja (alto)
const RAMPA = () => [tok("--sec1"), tok("--sec2"), tok("--sec3"), tok("--sec4")];   // niveles ordenados de C: una sola rampa azul
const TIT = { lluvia: "Intensidad de lluvia", previa: "Lluvia previa (72 h)", caudal: "Caudal previo", tendencia: "Tendencia del caudal" };
function pertenencia(id, nombre, valor, mu) {
  const d = DEF.entradas[nombre], cc = COLT(), terminos = Object.keys(d.terminos), trazas = [];
  terminos.forEach((t, i) => trazas.push({ x: d.x, y: d.terminos[t], mode: "lines", name: nom(t), line: { color: cc[i], width: 2 }, hovertemplate: nom(t) + " %{y:.2f}" }));
  const shapes = [], ann = [];
  if (valor !== null && valor !== undefined) {
    shapes.push({ type: "line", x0: valor, x1: valor, y0: 0, y1: 1.04, line: { color: tok("--tinta"), width: 1.5, dash: "dot" } });
    terminos.forEach((t, i) => { const m = mu[t]; if (m > 0.005) trazas.push({ x: [valor], y: [m], mode: "markers", marker: { color: cc[i], size: 10, line: { color: tok("--superficie"), width: 2 } }, showlegend: false, hovertemplate: `${nom(t)}: ${m.toFixed(2)}<extra></extra>` }); });
    ann.push({ x: valor, y: 1.04, text: `<b>${f(valor, nombre === "caudal" ? 1 : 2)}</b>`, showarrow: false, yanchor: "bottom", font: { size: 11.5, color: tok("--tinta") } });
  }
  const xr = nombre === "caudal" ? [0, 80] : nombre === "lluvia" ? [0, 15] : nombre === "previa" ? [0, 60] : null;
  dibuja(id, trazas, base({ title: { text: `<b>${TIT[nombre]}</b> · ${d.unidad}`, font: { size: 12, color: tok("--tinta") }, x: 0.01, xanchor: "left" }, margin: { l: 34, r: 8, t: 44, b: 46 },
    yaxis: EJE({ range: [0, 1.18], dtick: 0.5 }), xaxis: EJE(xr ? { range: xr } : {}), shapes, annotations: ann, hovermode: "x", legend: { orientation: "h", x: 0, y: -0.28, font: { size: 11, color: tok("--tinta2") } } }));
}
function graficosEntrada(contenedor, prefijo, valores, mus) {
  const c = $(contenedor);
  if (!c.children.length) c.innerHTML = ["lluvia", "previa", "caudal", "tendencia"].map((n) => `<div id="${prefijo}${n}" class="graf"></div>`).join("");
  ["lluvia", "previa", "caudal", "tendencia"].forEach((n) => pertenencia(prefijo + n, n, valores ? valores[n] : null, mus ? mus[n] : null));
}
function graficoSalida(id, agregada, centroide) {
  const s = DEF.salida, r = RAMPA(), trazas = [];
  Object.entries(s.terminos).forEach(([t, mf], i) => trazas.push({ x: s.x, y: mf, mode: "lines", name: nom(t), line: { color: r[i], width: agregada ? 1.4 : 2.2, dash: agregada ? "dot" : "solid" }, hovertemplate: nom(t) + " %{y:.2f}" }));
  const shapes = [];
  if (agregada) {
    trazas.push({ x: s.x, y: agregada, mode: "lines", name: "Salida agregada", fill: "tozeroy", line: { color: col.s2(), width: 2 }, fillcolor: col.s2() + "38" });
    shapes.push({ type: "line", x0: centroide, x1: centroide, y0: 0, y1: 1.04, line: { color: tok("--tinta"), width: 2 } });
  }
  dibuja(id, trazas, base({ margin: { l: 36, r: 10, t: 34, b: 56 }, xaxis: EJE({ title: TITULO("coeficiente de escorrentía C"), range: [0, 1] }), yaxis: EJE({ range: [0, 1.15], dtick: 0.5 }), shapes, hovermode: "x",
    legend: { orientation: "h", x: 0, y: -0.3, font: { size: 11, color: tok("--tinta2") } },
    annotations: agregada ? [{ x: centroide, y: 1.05, text: `<b>centroide C = ${f(centroide, 3)}</b>`, showarrow: false, yanchor: "bottom", font: { size: 12, color: tok("--tinta") } }] : [] }));
}

/* ---------------------------------------------------------------- 2 · SIMULADOR */
const CONTROLES = [
  { grupo: "Tormenta" },
  { id: "lluvia_mm", et: "Lluvia total sobre la cuenca", min: 0, max: 250, paso: 1, v: 60, u: "mm" },
  { id: "duracion_h", et: "Duración", min: 1, max: 96, paso: 1, v: 18, u: "h" },
  { id: "pico_pos", et: "Cuándo está el pico de intensidad", min: 0.05, max: 0.95, paso: 0.05, v: 0.4, fmt: (v) => Math.round(v * 100) + " % de la duración" },
  { id: "forma", et: "Forma", tipo: "select", opciones: [["triangular", "Con pico (triangular)"], ["uniforme", "Uniforme (persistente)"]], v: "triangular" },
  { grupo: "Reparto entre zonas (× lluvia)" },
  { id: "f_cabecera", et: "Cabecera (llega 6 h después)", min: 0, max: 2.5, paso: 0.1, v: 1 },
  { id: "f_medio", et: "Tramo medio (3 h)", min: 0, max: 2.5, paso: 0.1, v: 1 },
  { id: "f_final", et: "Final de cuenca (1 h)", min: 0, max: 2.5, paso: 0.1, v: 1 },
  { grupo: "Estado de la cuenca antes de la tormenta" },
  { id: "q0", et: "Caudal inicial", log: [0.5, 300], v: 8, u: "m³/s" },
  { id: "tendencia", et: "Tendencia del caudal en 24 h", min: -60, max: 100, paso: 5, v: 0, u: "%" },
  { id: "lluvia_previa_mm", et: "Lluvia de los 5 días anteriores", min: 0, max: 200, paso: 1, v: 10, u: "mm" },
  { id: "humedad_auto", et: "Calcular la humedad W con esos 5 días", tipo: "check", v: false },
  { id: "humedad_mm", et: "Humedad acumulada W de la cuenca", min: 0, max: 300, paso: 1, v: 60, u: "mm" },
];
const PRESETS = {
  "Cuenca seca + tormenta fuerte": { lluvia_mm: 80, duracion_h: 12, q0: 2, lluvia_previa_mm: 0, humedad_mm: 10, tendencia: 0, humedad_auto: false },
  "La misma tormenta con la cuenca húmeda": { lluvia_mm: 80, duracion_h: 12, q0: 25, lluvia_previa_mm: 60, humedad_mm: 150, tendencia: 10, humedad_auto: false },
  "Lluvia persistente sobre cuenca seca": { lluvia_mm: 110, duracion_h: 96, forma: "uniforme", q0: 2.1, lluvia_previa_mm: 5, humedad_mm: 25, tendencia: 0, humedad_auto: false },
  "Diluvio": { lluvia_mm: 200, duracion_h: 24, pico_pos: 0.5, q0: 60, lluvia_previa_mm: 100, humedad_mm: 200, tendencia: 30, humedad_auto: false },
  "Sin lluvia (recesión)": { lluvia_mm: 0, q0: 30, tendencia: -10 },
};
const S = {};
let ultimaSim = null, peticion = 0, temporizador = null;
const logaVal = (c, s) => c.log[0] * Math.exp((s / 100) * Math.log(c.log[1] / c.log[0]));
const valaLog = (c, v) => (100 * Math.log(v / c.log[0])) / Math.log(c.log[1] / c.log[0]);
const rellena = (el) => el.style.setProperty("--p", `${100 * (el.value - el.min) / (el.max - el.min)}%`);

function construyeControles() {
  $("controles").innerHTML = CONTROLES.map((c) => {
    if (c.grupo) return `<div class="grupo">${c.grupo}</div>`;
    if (c.tipo === "select") return `<div class="ctl"><label for="c-${c.id}"><span>${c.et}</span></label><select id="c-${c.id}">${c.opciones.map((o) => `<option value="${o[0]}">${o[1]}</option>`).join("")}</select></div>`;
    if (c.tipo === "check") return `<div class="ctl"><label><span>${c.et}</span><input type="checkbox" id="c-${c.id}"></label></div>`;
    const [mn, mx, st] = c.log ? [0, 100, 1] : [c.min, c.max, c.paso];
    return `<div class="ctl"><label for="c-${c.id}"><span>${c.et}</span><output id="o-${c.id}"></output></label><input type="range" id="c-${c.id}" min="${mn}" max="${mx}" step="${st}"></div>`;
  }).join("");
  CONTROLES.filter((c) => c.id).forEach((c) => {
    const el = $("c-" + c.id);
    ["input", "change"].forEach((ev) => el.addEventListener(ev, () => { leeControl(c); programa(); }));
    ponControl(c, c.v);
  });
  $("presets").innerHTML = Object.keys(PRESETS).map((n) => `<button data-p="${n}">${n}</button>`).join("");
  $("presets").querySelectorAll("button").forEach((b) => b.addEventListener("click", () => {
    Object.entries(PRESETS[b.dataset.p]).forEach(([k, v]) => ponControl(CONTROLES.find((c) => c.id === k), v)); S.hora = -1;
    $("presets").querySelectorAll("button").forEach((x) => x.classList.toggle("sel", x === b)); programa();
  }));
  $("hora").addEventListener("input", () => { S.hora = +$("hora").value; rellena($("hora")); programa(120); });
}
function ponControl(c, v) {
  S[c.id] = v; const el = $("c-" + c.id);
  if (c.tipo === "select") el.value = v; else if (c.tipo === "check") el.checked = !!v; else { el.value = c.log ? valaLog(c, v) : v; rellena(el); }
  muestra(c);
}
function leeControl(c) {
  const el = $("c-" + c.id);
  S[c.id] = c.tipo === "select" ? el.value : c.tipo === "check" ? el.checked : c.log ? logaVal(c, +el.value) : +el.value;
  if (c.tipo !== "select" && c.tipo !== "check") rellena(el);
  muestra(c);
  document.querySelectorAll("#presets button").forEach((x) => x.classList.remove("sel"));
}
function muestra(c) {
  const o = $("o-" + c.id);
  if (c.id === "humedad_mm") $("c-humedad_mm").disabled = !!S.humedad_auto;
  if (!o) return;
  const v = S[c.id]; o.textContent = c.fmt ? c.fmt(v) : `${f(v, c.paso && c.paso < 1 ? 1 : (c.log && v < 10 ? 1 : 0))} ${c.u || ""}`;
}
function programa(espera = 220) { clearTimeout(temporizador); temporizador = setTimeout(simula, espera); }
async function simula() {
  const id = ++peticion, zona = document.querySelector("#simulador .resultado");
  zona.style.opacity = 0.55;
  try {
    muestra(CONTROLES.find((c) => c.id === "humedad_mm"));
    const r = await api("/api/simular", { method: "POST", body: JSON.stringify(Object.assign({}, S, { hora: S.hora === undefined ? -1 : S.hora })) });
    if (id !== peticion) return;
    ultimaSim = r; error(""); pintaSim(r);
  } catch (e) { error(e.message); }
  finally { if (id === peticion) zona.style.opacity = 1; }
}
function pintaSim(r) {
  const R = r.resumen, n = r.t.length, ins = r.inspector, st = estadoRio(r.m3, R.aviso_chms);
  $("sim-tarjetas").innerHTML =
    tarjeta("Pico simulado", `${f(R.pico)} m³/s`, `a las ${R.hora_pico} h de empezar la lluvia`) +
    tarjeta("Seguimiento (no oficial)", estadoHTML(st.clase, st.texto), st.det) +
    tarjeta("Aviso CHMS", R.aviso_chms || "Ninguno", R.aviso_chms ? "umbral más alto alcanzado" : "amarillo desde 200 m³/s") +
    tarjeta("C medio ponderado", f(R.C_medio, 2), `lluvia ${f(R.lluvia_total)} mm · tendencia ${f(R.tendencia, 0)} %`);
  const L = lineasNiveles(r.m3, { Amarillo: 200, Naranja: 280, Rojo: 480 }, R.pico);
  const ymax = Math.max(R.pico * 1.18, R.q0 * 1.2, 2, ...L.shapes.map((s) => s.y0 * 1.14));
  const marca = { type: "line", xref: "x", yref: "paper", x0: ins.hora, x1: ins.hora, y0: 0, y1: 1, line: { color: col.s2(), width: 1.6, dash: "dot" } };
  hidro("g-sim", { fechas: false, tituloX: "horas desde el inicio de la lluvia", ymax, lluvia: { x: r.t, y: r.lluvia, nombre: "Lluvia areal (mm/h)" },
    series: [{ x: r.t, y: r.q, nombre: "Caudal simulado", color: col.s1(), ancho: 2.6, fill: true }], shapes: L.shapes.concat([marca]),
    anotaciones: L.ann.concat([{ xref: "x", yref: "paper", x: ins.hora, y: 0.7, text: "hora inspeccionada", showarrow: false, yanchor: "bottom", xanchor: "left", xshift: 4, font: { size: 10.5, color: tok("--tinta2") } }]) });
  tablaVista("g-sim", ["Hora", "Lluvia areal (mm/h)", "Caudal (m³/s)", "C", "Compuerta G", "Humedad W (mm)"], r.t.map((h, i) => [h, f(r.lluvia[i], 2), f(r.q[i], 2), f(r.C[i], 3), f(r.G[i], 2), f(r.humedad[i], 0)]));
  // C y compuerta arriba (misma escala 0-1), humedad debajo: dos paneles, ningún doble eje
  dibuja("g-C", [
    { x: r.t, y: r.C, mode: "lines", name: "C (con compuerta)", line: { color: col.s2(), width: 2, shape: "hv" }, hovertemplate: "C = %{y:.3f}" },
    { x: r.t, y: r.G, mode: "lines", name: "Compuerta G", line: { color: col.s3(), width: 2 }, hovertemplate: "G = %{y:.2f}" },
    { x: r.t, y: r.humedad, mode: "lines", name: "Humedad W (mm)", xaxis: "x2", yaxis: "y2", line: { color: tok("--tinta2"), width: 2 }, fill: "tozeroy", fillcolor: tok("--tinta2") + "1A", hovertemplate: "W = %{y:.0f} mm" }],
    base({ margin: { l: 52, r: 18, t: 16, b: 56 }, xaxis: EJE({ anchor: "y", domain: [0, 1], showticklabels: false }), yaxis: EJE({ domain: [0.36, 1], range: [0, 1.05], title: TITULO("C · G") }),
      xaxis2: EJE({ anchor: "y2", matches: "x", domain: [0, 1], title: TITULO("horas desde el inicio de la lluvia") }), yaxis2: EJE({ domain: [0, 0.27], rangemode: "tozero", nticks: 3, title: TITULO("W · mm") }),
      shapes: [{ type: "line", xref: "x", yref: "paper", x0: ins.hora, x1: ins.hora, y0: 0, y1: 1, line: { color: col.s2(), width: 1.4, dash: "dot" } }] }));
  $("sim-m3").innerHTML = tablaM3(r.m3);
  // inspector
  const hs = $("hora"); hs.max = n - 1; hs.value = ins.hora; rellena(hs); $("hora-v").textContent = `${ins.hora} h (zona: ${ins.zona})`;
  $("ins-resumen").innerHTML = `En esa hora llueven <b>${f(ins.valores.lluvia, 2)} mm/h</b> en la zona ${ins.zona}; la lluvia previa (72 h) vale <b>${f(ins.valores.previa)} mm</b>, y el río va por <b>${f(ins.valores.caudal)} m³/s</b> (lo que el propio modelo acaba de simular) con un cambio del <b>${f(ins.valores.tendencia, 0)} %</b> en 24 h. Se activan ${ins.n_reglas_activas} de las 81 reglas.`;
  graficosEntrada("ins-grid", "ins-", ins.valores, ins.pertenencias);
  graficoSalida("g-salida", ins.agregada, ins.C_difuso);
  // reglas: cada condición con su grado de pertenencia; la activación de la regla es el mínimo de los cuatro (el eslabón más débil, resaltado)
  const VARS = [["caudal", "caudal"], ["previa", "lluvia previa"], ["lluvia", "intensidad"], ["tendencia", "tendencia"]];
  const maxF = Math.max(0.001, ...ins.reglas.map((x) => x.fuerza));
  const filaRegla = (x) => {
    const g = VARS.map(([v]) => ins.pertenencias[v][x[v]]), mn = Math.min(...g);
    return "<tr>" + VARS.map(([v], i) => `<td class="${g[i] - mn < 1e-9 ? "debil" : "mu"}">${nom(x[v])} <span class="gr">${f(g[i], 2)}</span></td>`).join("") +
      `<td>${nom(x.nivel)}</td><td class="n"><span class="barra-regla" style="width:${Math.round(38 * x.fuerza / maxF)}px"></span> ${f(x.fuerza, 2)}</td></tr>`;
  };
  $("ins-reglas").innerHTML = `<div class="tabla-vista"><table class="reglas"><thead><tr><th>SI caudal</th><th>y lluvia previa</th><th>y intensidad</th><th>y tendencia</th><th>ENTONCES C</th><th class="n">Activación</th></tr></thead><tbody>` +
    ins.reglas.slice(0, 8).map(filaRegla).join("") + "</tbody></table></div>" +
    `<p class="nota">Cada condición lleva su grado de pertenencia, de 0 a 1 (un mismo valor puede ser a la vez «medio» y «alto»). La regla se activa con el <b>mínimo</b> de los cuatro (Mamdani, conector Y): el eslabón más débil, resaltado. Las reglas con el mismo consecuente se unen con el máximo y la salida se defuzzifica por centroide.</p>`;
  $("ins-cadena").innerHTML = `C del difuso <b>${f(ins.C_difuso, 3)}</b> × escala de calibración <b>${f(ins.escala_c, 3)}</b> × compuerta de humedad <b>${f(ins.G, 3)}</b> (W = ${f(ins.humedad, 0)} mm) = <b>C = ${f(ins.C_final, 3)}</b>. ` +
    `Es decir, el ${pct(ins.C_final, 1)} de esa lluvia llega rápido al río; el resto se infiltra y alimenta el caudal base.`;
}
async function iniSimulador() {
  await definicion(); construyeControles(); repintores.simulador = () => ultimaSim && pintaSim(ultimaSim); await simula();
}

/* ---------------------------------------------------------------- 3 · EL DIFUSO POR DENTRO */
function pintaDifuso() {
  graficosEntrada("dif-grid", "dif-", null, null);
  graficoSalida("g-dif-salida", null, null);
  const g = DEF.compuerta, W = Array.from({ length: 251 }, (_, i) => i), G = (a) => W.map((w) => g.g0 + (1 - g.g0) * Math.min(Math.max((w - a) / g.ancho, 0), 1));
  dibuja("g-gate", [
    { x: W, y: G(g.a_humeda), mode: "lines", name: "Caudal no bajo", line: { color: col.s3(), width: 2.4 } },
    { x: W, y: G(g.a_seca), mode: "lines", name: "Caudal bajo (< 5 m³/s)", line: { color: col.s2(), width: 2.4 } }],
    base({ xaxis: EJE({ title: TITULO(`humedad acumulada W (mm, memoria de ${f(g.tau_d, 0)} días)`) }), yaxis: EJE({ title: TITULO("compuerta G"), range: [0, 1.05] }), hovermode: "x" }));
}
async function iniDifuso() {
  await definicion(); pintaDifuso(); repintores.difuso = pintaDifuso;
  const g = DEF.compuerta;
  $("gate-nota").innerHTML = `G va de ${f(g.g0, 2)} (cuenca sin recargar) a 1 (recargada). Con el caudal bajo hace falta mucha más lluvia acumulada para recargarla: el umbral es ${f(g.a_seca, 0)} mm (frente a ${f(g.a_humeda, 0)} mm) y la transición dura ${f(g.ancho, 0)} mm. Es una pertenencia difusa a «cuenca recargada» cuyo umbral depende del conjunto difuso «caudal bajo»: la parte del sistema que más aporta a la exactitud (pestaña 4).`;
  const sel = $("filtro-regla"); ["bajo", "medio", "alto", "muy_alto"].forEach((n) => sel.insertAdjacentHTML("beforeend", `<option value="${n}">${nom(n)}</option>`));
  const pinta = () => { const v = sel.value, rs = DEF.reglas.filter((r) => !v || r.nivel === v);
    $("dif-reglas").innerHTML = `<table><thead><tr><th>#</th><th>Caudal previo</th><th>Lluvia previa</th><th>Lluvia</th><th>Tendencia</th><th>C</th></tr></thead><tbody>${rs.map((r) => `<tr><td>${DEF.reglas.indexOf(r) + 1}</td><td>${nom(r.caudal)}</td><td>${nom(r.previa)}</td><td>${nom(r.lluvia)}</td><td>${nom(r.tendencia)}</td><td><b>${nom(r.nivel)}</b></td></tr>`).join("")}</tbody></table>`; };
  sel.addEventListener("change", pinta); pinta();
}

/* ---------------------------------------------------------------- 4 · VALIDACIÓN */
async function iniValidacion() {
  const v = await api("/api/validacion");
  $("val-cont").innerHTML = `<p class="intro">${v.intro}</p>` + v.secciones.map((s) => `<article class="caja"><div class="caja-cab"><div><h2>${s.titulo}</h2>${s.texto ? `<p class="sub" style="max-width:100ch">${s.texto}</p>` : ""}</div></div>` +
    (s.tablas || []).map((t) => `<div class="tabla-vista" style="max-height:none"><table><thead><tr>${t.cab.map((c, i) => `<th class="${i > 0 && t.num !== false ? "n" : ""}">${c}</th>`).join("")}</tr></thead><tbody>${t.filas.map((r, k) => `<tr class="${(t.resaltar || []).includes(k) ? "mejor" : ""}">${r.map((c, i) => `<td class="${i > 0 && t.num !== false ? "n" : ""}">${c}</td>`).join("")}</tr>`).join("")}</tbody></table></div>${t.nota ? `<p class="nota">${t.nota}</p>` : ""}<div style="height:10px"></div>`).join("") +
    (s.conclusion ? `<p style="margin-top:6px"><b>${s.conclusion}</b></p>` : "") + (s.fuente ? `<p class="nota">Fuente: ${s.fuente}</p>` : "") + "</article>").join("");
}

/* ---------------------------------------------------------------- 5 · DATOS Y LÍMITES */
async function iniDatos() {
  const d = await api("/api/datos"), mx = Object.entries(d.maximos_anuales), ret = Object.entries(d.retorno);
  $("dat-cont").innerHTML = `
  <div class="tarjetas">${tarjeta("Serie horaria", `${d.horas.toLocaleString("es-ES")} h`, `${d.desde.slice(0, 10)} a ${d.hasta.slice(0, 10)} · ${d.huecos} huecos`) +
    tarjeta("Caudal máximo", `${f(d.maximo)} m³/s`, "horario, 2016-2026") + tarjeta("p90 · p95 · p99", `${f(d.percentiles.p90, 0)} · ${f(d.percentiles.p95, 0)} · ${f(d.percentiles.p99, 0)}`, "m³/s: niveles de seguimiento") +
    tarjeta("Horas sobre el amarillo oficial", `${d.horas_sobre_oficial}`, `${d.umbrales_chms.Amarillo} m³/s, en diez años`)}</div>
  <div class="dos-col igual">
    <article class="caja"><div class="caja-cab"><div><h2>Máximos anuales y niveles de retorno</h2></div></div>
      <div class="tabla-vista"><table><thead><tr><th>Año hidrológico</th><th class="n">Máximo horario (m³/s)</th></tr></thead><tbody>${mx.map(([a, v]) => `<tr><td>${a}</td><td class="n">${f(v)}</td></tr>`).join("")}</tbody></table></div>
      <p class="nota">Ajuste de Gumbel a diez máximos anuales (orientativo):</p>
      <div class="tabla-vista"><table><thead><tr><th>Periodo de retorno</th>${ret.map(([t]) => `<th class="n">${t.slice(1)} años</th>`).join("")}</tr></thead><tbody><tr><td>Caudal (m³/s)</td>${ret.map(([, v]) => `<td class="n">${f(v, 0)}</td>`).join("")}</tr></tbody></table></div>
      <p class="nota">Los umbrales oficiales de la CHMS (amarillo ${d.umbrales_chms.Amarillo}, naranja ${d.umbrales_chms.Naranja}, rojo ${d.umbrales_chms.Rojo} m³/s) corresponden a crecidas muy poco frecuentes (el amarillo, a un periodo de retorno de unos 20 años) y no se han alcanzado en diez años. Es razonable: junto al cauce, en la estación y aguas arriba, es probable que no haya población ni infraestructuras clave (hipótesis, sin confirmar). Por eso el seguimiento M3 usa niveles propios, marcados como no oficiales.</p></article>
    <article class="caja"><div class="caja-cab"><div><h2>Qué sabe y qué no sabe hacer el sistema</h2></div></div><ul class="lista">
      <li><b>Funciona</b> con la cuenca húmeda y con crecidas: la validación horaria 2023-2026 acierta el 86 % del pico de las crecidas ≥ 60 m³/s y detecta 10 de 14 de las ≥ 95 m³/s, aunque en un episodio concreto puede quedarse muy corto (el 25-feb-2024 hubo 164 m³/s y salen unos 57).</li>
      <li><b>No sabe</b> qué lluvia llegará: el error de la previsión de lluvia es el principal límite. Infravalora ~19 % de media (24 % en la cabecera): se corrige por estación antes de simular, lo que quita el sesgo medio pero no el error de cada tormenta y da más falsas alarmas. A 4 días ya no sirve.</li>
      <li><b>Error irreducible del pico: ±30 %.</b> Con todas las variables conocidas al empezar un episodio solo se explica el 2-7 % de ese error: lo demás depende de lo que 3 pluviómetros no ven y de cuándo sale el agua que la cuenca ya tenía almacenada.</li>
      <li><b>Cuenca muy seca:</b> tiende a sobrestimar (~11 % en mediana). La ola de noviembre de 2026 (real 20 m³/s) sale a unos 41.</li>
      <li><b>Por encima de 176 m³/s no hay datos</b>: todo lo que diga ahí es extrapolación.</li>
      <li><b>Nieve y agua almacenada:</b> sin temperatura no puede modelarse. El agua que el modelo no reproduce en las crecidas de invierno no es lluvia que falte: en ningún episodio sale más agua de la medida, y en febrero de 2024 el río soltó tarde y de golpe el 62 % de la lluvia. Puede ser deshielo, suelo o acuífero; con lluvia y caudal no se separan.</li>
      <li><b>Incendios (julio de 2022, 27 % de la cuenca):</b> no se detecta un efecto robusto (factor ×1,05, intervalo del 90 % de ×0,88 a ×1,27). No se descarta hasta un +25 %.</li>
      <li><b>Lectura en vivo:</b> el portal SAIH no tiene API; se lee con un Chromium controlado por Playwright, solo al pulsar «Actualizar ahora». Si cambia su maquetación, la lectura falla hasta que se ajuste. Sin Playwright, la aplicación trabaja con los datos archivados.</li>
      <li>No sustituye a los avisos oficiales de la CHMS ni de Protección Civil.</li></ul></article>
  </div>`;
}

iniAhora().catch((e) => error(e.message)); cargado.ahora = true;
