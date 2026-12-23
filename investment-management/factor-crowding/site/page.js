/* Draws the page from D. Charts are drawn at the exact width of the space they sit in, so their text is always the size it says. */
const $ = id => document.getElementById(id);
const C = { deep: "#1d3443", ink2: "#4c606c", muted: "#6f818b", line: "#dfe6e9", go: "#1f8a5b", bad: "#b9482f", old: "#9db0b9", lit: "#6fd0a2" };
const num = (v, d = 1, plus = true) => { const a = Math.abs(v).toFixed(d); return (+a === 0 ? "" : v > 0 ? (plus ? "+" : "") : "−") + a; };
const txt = (x, y, s, o = {}) => `<text x="${x}" y="${y}" font-size="${o.s || 15}" fill="${o.f || C.ink2}" text-anchor="${o.a || "start"}" font-weight="${o.w || 400}">${s}</text>`;
const svg = (W, H, label, body) => `<svg width="${W}" viewBox="0 0 ${W} ${H}" role="img" aria-label="${label || ""}">${body}</svg>`;
const room = (el, max) => Math.min(Math.max(Math.floor(el.clientWidth), 240), max);
const clueRoom = () => { const w = $("gamebox").clientWidth; return Math.min(innerWidth > 860 ? Math.floor((w - 112) / 3) : w, 460); };
const path = pts => "M" + pts.map(p => p[0].toFixed(1) + "," + p[1].toFixed(1)).join("L");
const tip = $("tip");
function tips(el) {
  el.querySelectorAll("[data-tip]").forEach(n => {
    n.onmousemove = e => { tip.textContent = n.dataset.tip; tip.style.opacity = 1; tip.style.left = Math.min(e.clientX + 12, innerWidth - 270) + "px"; tip.style.top = e.clientY - 38 + "px"; };
    n.onmouseleave = () => tip.style.opacity = 0;
  });
}
const fmt = (v, c) => (c.pre || "") + num(v, c.dec ?? 1, c.plus !== false) + (c.unit || "");

/* bars, one per row: used in the clues, the sections and the explorer */
function bars(W, c) {
  const vs = c.rows.map(r => r.v), hi = Math.max(c.hi ?? 0, 0, ...vs), lo = Math.min(c.lo ?? 0, 0, ...vs), tight = c.inline, lab = tight ? tight : 0, step = tight ? 30 : 54;
  const longest = Math.max(...c.rows.map(r => fmt(r.v, c).length)) * 9 + 12, room0 = W - lab - longest * (lo < 0 && tight ? 2 : 1), k = room0 / (hi - lo || 1), z = lab + (lo < 0 && tight ? longest : 0) - lo * k;
  let s = "";
  c.rows.forEach((r, i) => {
    const y = i * step, w = Math.max(Math.abs(r.v) * k, 1.5), by = tight ? y + 4 : y + 21, h = tight ? 20 : 22, neg = r.v < 0;
    s += txt(0, tight ? y + 19 : y + 14, r.l) + `<rect x="${neg ? z - w : z}" y="${by}" width="${w}" height="${h}" rx="3" fill="${C[r.c] || r.c || C.deep}"${r.t ? ` data-tip="${r.t}"` : ""}/>`;
    s += tight && neg ? txt(z - w - 6, by + 15, fmt(r.v, c), { w: 700, f: C.deep, a: "end" }) : txt(neg ? z + 7 : z + w + 7, by + 16, fmt(r.v, c), { w: 700, f: C.deep });
  });
  const H = c.rows.length * step;
  if (lo < 0) c.rows.forEach((_, i) => s += `<line x1="${z}" x2="${z}" y1="${i * step + (tight ? 0 : 19)}" y2="${i * step + (tight ? step : 45)}" stroke="${C.muted}"/>`);
  return svg(W, H, c.label, s);
}

/* one or more lines */
function lines(W, c) {
  const all = c.series.flatMap(s => s.y).filter(v => v !== null).concat(c.refs ? c.refs.map(r => r.v) : [], c.ticks || []), H = c.h || 240, L = c.ticks ? c.left || 48 : 4, R = c.right || 8, T = 16, B = 30;
  let hi = c.hi ?? Math.max(...all), lo = c.lo ?? Math.min(...all); const pad = (hi - lo) * .06 || 1; if (c.hi === undefined) hi += pad; if (c.lo === undefined) lo -= pad;
  const xs = c.x || c.series[0].y.map((_, i) => i), x0 = xs[0], x1 = xs.at(-1), x = v => L + (v - x0) / (x1 - x0) * (W - L - R), y = v => T + (hi - v) / (hi - lo) * (H - T - B);
  let s = "";
  (c.ticks || []).forEach(v => s += `<line x1="${L}" x2="${W - R}" y1="${y(v)}" y2="${y(v)}" stroke="${v === 0 ? C.muted : C.line}"/>` + txt(L - 7, y(v) + 5, fmt(v, { ...c, dec: c.tdec ?? 0, plus: false }), { a: "end", s: 14 }));
  (c.refs || []).forEach(r => s += `<line x1="${L}" x2="${W - R}" y1="${y(r.v)}" y2="${y(r.v)}" stroke="${C.muted}"${r.solid ? "" : ` stroke-dasharray="4 4"`}/>` + (r.l ? txt(r.end ? W - R : L + 2, y(r.v) + (r.below ? 18 : -7), r.l, { s: 14, a: r.end ? "end" : "start" }) : ""));
  c.series.forEach(q => {
    const pts = q.y.map((v, i) => v === null ? null : [x(xs[i]), y(v)]).filter(Boolean);
    s += `<path d="${path(pts)}" fill="none" stroke="${C[q.c] || q.c}" stroke-width="${q.w || 2.4}"${q.dash ? ` stroke-dasharray="5 4"` : ""}/>`;
    if (q.dot) s += `<circle cx="${pts.at(-1)[0]}" cy="${pts.at(-1)[1]}" r="4.5" fill="${C[q.c] || q.c}"/>`;
    if (q.l) s += txt(q.lx ? x(q.lx) : W - R, q.ly !== undefined ? y(q.ly) : pts.at(-1)[1] - 10, q.l, { a: q.lx ? "middle" : "end", w: 700, f: q.c === "old" ? C.ink2 : C[q.c] || q.c });
  });
  (c.xt || []).forEach(([v, l], i, a) => s += txt(x(v), H - 6, l, { s: 14, a: i === 0 ? "start" : i === a.length - 1 ? "end" : "middle" }));
  return svg(W, H, c.label, s);
}

/* grouped columns */
function cols(W, c) {
  const small = W < 560, H = small ? 260 : 320, n = c.groups.length, m = c.key.length, bw = W / n, bar = Math.min(84, Math.floor(bw * .8 / m) - 4), T = 26, B = 44, vs = c.groups.flatMap(g => g.v), hi = Math.max(0, ...vs) * 1.06, lo = Math.min(0, ...vs) * 1.5, y = v => T + (hi - v) / (hi - lo || 1) * (H - T - B);
  let s = "";
  c.groups.forEach((g, i) => {
    const cx = i * bw + bw / 2, x0 = cx - (m * (bar + 4) - 4) / 2;
    g.v.forEach((v, j) => {
      const bx = x0 + j * (bar + 4);
      s += `<rect x="${bx}" y="${Math.min(y(v), y(0))}" width="${bar}" height="${Math.max(Math.abs(y(v) - y(0)), 1.5)}" rx="4" fill="${C[c.key[j][0]]}"${g.t ? ` data-tip="${g.t[j]}"` : ""}/>` + txt(bx + bar / 2, v >= 0 ? y(v) - 8 : y(v) + 18, small && bar < 56 ? num(v, c.dec, c.plus !== false) : fmt(v, c), { a: "middle", w: 700, f: C.deep, s: small ? 14 : 16 });
    });
    s += txt(cx, H - 8, small && g.s ? g.s : g.l, { a: "middle", s: small ? 14 : 16, f: C.deep });
  });
  return svg(W, H, c.label, s + `<line x1="0" x2="${W}" y1="${y(0)}" y2="${y(0)}" stroke="${C.muted}"/>`);
}

const draw = { bars, lines, cols };

/* ---------- opening picture ---------- */
function hero() {
  const h = D.hero, W = 560, H = 300; let s = `<line x1="0" x2="${W}" y1="${H - 2}" y2="${H - 2}" stroke="#4d6573"/>`;
  if (h.dots) {
    const xs = h.dots.map(p => p[0]), ys = h.dots.map(p => p[1]), a = Math.min(...xs), b = Math.max(...xs), lo = Math.min(...ys), hi = Math.max(...ys), x = v => 10 + (v - a) / (b - a) * (W - 20), y = v => 14 + (hi - v) / (hi - lo) * (H - 40);
    h.dots.forEach(p => s += (h.stems ? `<line x1="${x(p[0])}" x2="${x(p[0])}" y1="${y(p[1]) + 5}" y2="${H - 2}" stroke="#304b5a"/>` : "") + `<circle cx="${x(p[0])}" cy="${y(p[1])}" r="${h.r || 4}" fill="${p[2] ? "#6fd0a2" : "#1d3443"}" stroke="${p[2] ? "#6fd0a2" : "#c6d4da"}" stroke-width="1.3"/>`);
  } else {
    const all = h.lines.flat(), lo = Math.min(...all), hi = Math.max(...all), y = v => 12 + (hi - v) / (hi - lo) * (H - 34);
    h.lines.forEach((l, i) => { const on = i === h.lines.length - 1; s += `<path d="${path(l.map((v, j) => [j / (l.length - 1) * W, y(v)]))}" fill="none" stroke="${on ? "#6fd0a2" : "#4d6b7b"}" stroke-width="${on ? 2.6 : 1.2}"/>`; });
  }
  $("hero").innerHTML = `<svg viewBox="0 0 ${W} ${H}" role="img" aria-label="${h.label}" style="width:100%">${s}</svg>`; $("herocap").textContent = h.caption;
}

/* ---------- the game ---------- */
let turn = 0, score = 0, chosen;
function show(choice) {
  chosen = choice;
  const G = D.game, box = $("gamebox");
  if (turn >= G.cases.length) {
    box.innerHTML = `<div class="ghead"><h3>You called ${score} of ${G.cases.length} correctly</h3></div><div class="act"><p style="font-size:17px;max-width:620px">${G.end}</p><button class="main" id="again">Play again</button></div>`;
    $("again").onclick = () => { turn = score = 0; show(); };
    return;
  }
  const c = G.cases[turn], done = choice !== undefined, W = clueRoom();
  let s = `<div class="ghead"><div><h3>${c.title}</h3><p>${c.sub}</p></div><div class="steps" role="img" aria-label="Example ${turn + 1} of ${G.cases.length}">${G.cases.map((_, i) => `<i class="${i <= turn ? "on" : ""}"></i>`).join("")}</div></div><div class="clues">`;
  c.clues.forEach(q => s += `<div class="clue"><h3>${q.head}${done && q.ok !== undefined ? `<span class="mark ${q.ok ? "yes" : "no"}">${q.ok ? "✓ " + (q.yes || "Passed") : "✕ " + (q.no || "Failed")}</span>` : ""}</h3>${q.text ? `<p class="small" style="margin-bottom:12px">${q.text}</p>` : ""}${draw[q.type](W, { h: 150, ...q })}</div>`);
  s += "</div>";
  if (!done) s += `<div class="act"><p>${G.ask}</p><button data-c="1">${G.yes}</button><button data-c="0">${G.no}</button></div>`;
  else {
    const right = (choice === 1) === c.right, g = box.clientWidth, PW = innerWidth > 860 ? Math.floor((g - 72) * 1.15 / 2.15) : Math.min(g, 620), col = c.good ? "go" : "bad";
    s += `<div class="reveal"><div><p class="out" style="color:${C[col]}">${c.out}</p><p class="small" style="margin-bottom:18px">${c.outsub}</p><p><b>${right ? "Good call." : "Not this time."}</b> ${c.lesson}</p></div><div>${lines(PW, { ...c.path, series: [{ y: c.path.y, c: col, w: 2.5, dot: true }] })}</div></div>
      <div class="act"><p></p><button class="main" id="next">${turn + 1 < G.cases.length ? "Next example" : "See your score"}</button></div>`;
  }
  box.innerHTML = s;
  box.querySelectorAll("[data-c]").forEach(b => b.onclick = () => { const v = +b.dataset.c; if ((v === 1) === c.right) score++; show(v); $("next").focus({ preventScroll: true }); });
  if (done) $("next").onclick = () => { turn++; show(); $("game").scrollIntoView(); };
}

/* ---------- sections ---------- */
const kv = (k, v, ok) => `<div class="kv"><span>${k}</span><b${ok === undefined || ok === null ? "" : ` class="${ok ? "yes" : "no"}"`}>${ok === undefined || ok === null ? "" : ok ? "✓ " : "✕ "}${v}</b></div>`;
$("sections").innerHTML = D.sections.map((s, i) => `<section${i % 2 ? "" : ` class="band"`}><div class="wrap"><div class="sh"><h2>${s.h2}</h2><p class="read">${s.read}</p></div>${s.explore ? `<div class="pick" id="p${i}"></div><div class="today"><div id="e${i}"></div><div id="d${i}" aria-live="polite"></div></div>`
  : `<div class="${{ 1: "main2", 2: "two", 3: "three" }[s.charts.length]}">${s.charts.map((c, j) => `<div>${c.h3 ? `<h3>${c.h3}</h3>` : ""}${c.sub ? `<p class="small">${c.sub}</p>` : ""}${c.key ? `<div class="key">${c.key.map(k => `<span><i style="background:${C[k[0]]}"></i>${k[1]}</span>`).join("")}</div>` : ""}${c.slider ? `<input type="range" id="r${i}-${j}" min="${c.slider.min}" max="${c.slider.max}" step="${c.slider.step}" value="${c.slider.value}" aria-label="${c.slider.name}"><p class="small" id="l${i}-${j}" style="min-height:0"></p>` : ""}<div id="c${i}-${j}"></div>${c.note ? `<p class="small" style="min-height:0;margin-top:14px">${c.note}</p>` : ""}</div>`).join("")}</div>`}</div></section>`).join("");
function chart(i, j) {
  const c = D.sections[i].charts[j], el = $(`c${i}-${j}`), n = D.sections[i].charts.length; let q = c;
  if (c.slider) {
    const v = +$(`r${i}-${j}`).value, take = v * c.slider.times;
    $(`l${i}-${j}`).innerHTML = c.slider.text.replace("{v}", v.toFixed(c.slider.dec)).replace("{t}", take.toFixed(c.slider.dec));
    q = { ...c, rows: c.rows.map(r => { const x = r.v - take * (r.k ?? 1); return { ...r, v: x, c: x > 0 ? "go" : "bad" }; }) };
  }
  const W = room(el, n === 1 ? 860 : 540);
  if (c.wide && W > 560) q = { ...q, inline: c.wide };
  el.innerHTML = draw[c.type](W, q); tips(el);
}

/* ---------- explorer: dots to pick from, with the detail beside them ---------- */
const at = {};
function explore(i) {
  const E = D.sections[i].explore, st = at[i] ||= { f: E.filters ? E.start || E.filters[0] : null, k: null }, items = E.items.filter(q => !E.filters || q.f === st.f || st.f === "All");
  if (st.k === null || !items.some(q => q.id === st.k)) st.k = (items.find(q => q.hot) || items[0]).id;
  $(`p${i}`).innerHTML = (E.filters || []).map(f => `<button aria-pressed="${f === st.f}" data-f="${f}">${f}</button>`).join("");
  const el = $(`e${i}`), W = room(el, 760), H = W < 560 ? 300 : 360, L = E.left || 48, R = 14, T = 16, B = 42, xs = E.items.map(q => q.x), ys = E.items.map(q => q.y).concat(E.yt), px = (Math.max(...xs) - Math.min(...xs)) * .03, x0 = E.x0 ?? Math.min(...xs) - px, x1 = E.x1 ?? Math.max(...xs) + px, m0 = E.y0 ?? Math.min(...ys), m1 = E.y1 ?? Math.max(...ys);
  const x = v => L + (v - x0) / (x1 - x0) * (W - L - R), y = v => T + (m1 - v) / (m1 - m0) * (H - T - B), cl = (v, a, b) => Math.min(Math.max(v, a), b);
  let s = E.band ? `<rect x="${L}" y="${y(E.band[1])}" width="${W - L - R}" height="${y(E.band[0]) - y(E.band[1])}" fill="#e6edef"/>` : "";
  E.yt.forEach(v => s += `<line x1="${L}" x2="${W - R}" y1="${y(v)}" y2="${y(v)}" stroke="${v === 0 ? C.muted : C.line}"/>` + txt(L - 8, y(v) + 5, num(v, E.ydec ?? 0, E.plus !== false) + (E.yunit || ""), { a: "end", s: 14 }));
  E.xt.filter(v => v <= x1).forEach(v => s += txt(x(v), H - 22, (E.xunit ? num(v, 0, false) + E.xunit : v), { a: "middle", s: 14 }));
  if (E.xline !== undefined) s += `<line x1="${x(E.xline)}" x2="${x(E.xline)}" y1="${T}" y2="${H - B}" stroke="${C.muted}" stroke-dasharray="4 4"/>`;
  s += txt(W - R, H - 3, E.xlab, { a: "end" }) + txt(L + 8, T + 12, E.top, { f: C.ink2 }) + (E.bottom ? txt(L + 8, H - B - 8, E.bottom) : "");
  items.forEach(q => { const on = q.id === st.k, a = x(cl(q.x, x0, x1)), b = y(cl(q.y, m0, m1)); s += `<g class="dot" data-k="${q.id}" tabindex="0" role="button" aria-label="${q.name}" data-tip="${q.name}"><circle cx="${a}" cy="${b}" r="13" fill="transparent"/><circle cx="${a}" cy="${b}" r="${on ? 8 : 6}" fill="${q.hot ? C.go : C.deep}" stroke="#fff" stroke-width="2"/>${on ? `<circle cx="${a}" cy="${b}" r="12" fill="none" stroke="${C.deep}" stroke-width="2"/>` : ""}</g>`; });
  el.innerHTML = svg(W, H, E.label, s).replace('role="img"', 'role="group"'); tips(el);
  const q = items.find(v => v.id === st.k), d = $(`d${i}`);
  d.innerHTML = `<h3 style="font-size:21px;font-weight:400">${q.name}</h3><p class="small" style="margin-bottom:14px">${q.text}</p><div id="dc${i}"></div>${q.kv.map(r => kv(...r)).join("")}`;
  if (q.chart) $(`dc${i}`).innerHTML = draw[q.chart.type](room(d, 420), { h: 170, ...E.chart, ...q.chart });
  el.querySelectorAll(".dot").forEach(n => { const go = () => { st.k = n.dataset.k; tip.style.opacity = 0; explore(i); }; n.onclick = go; n.onkeydown = e => { if (e.key === "Enter" || e.key === " ") { e.preventDefault(); go(); $(`e${i}`).querySelector(`[data-k="${CSS.escape(st.k)}"]`).focus(); } }; });
  $(`p${i}`).querySelectorAll("button").forEach(b => b.onclick = () => { st.f = b.dataset.f; explore(i); });
}
function all() { show(chosen); D.sections.forEach((s, i) => s.explore ? explore(i) : s.charts.forEach((_, j) => chart(i, j))); }
hero(); $("gh").textContent = D.game.h2; $("gr").innerHTML = D.game.read; $("foot").innerHTML = D.foot.map(p => `<p>${p}</p>`).join("");
D.sections.forEach((s, i) => (s.charts || []).forEach((c, j) => { if (c.slider) $(`r${i}-${j}`).oninput = () => chart(i, j); }));
all();
let wide = innerWidth, wait; addEventListener("resize", () => { if (innerWidth === wide) return; wide = innerWidth; clearTimeout(wait); wait = setTimeout(all, 120); });
