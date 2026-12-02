const MODES = ["bm25", "vector", "hybrid", "hybrid+rerank"];
const MODE_NAMES = { bm25: "BM25 only", vector: "Vector only", hybrid: "Hybrid (RRF)", "hybrid+rerank": "Hybrid + rerank" };
const CORPORA = { all: "Both corpora", kubernetes: "Kubernetes", langchain: "LangChain" };
const $ = (sel) => document.querySelector(sel);
const esc = (s) => s.replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
const md = (s) => DOMPurify.sanitize(marked.parse(s));

function tabs(el, options, onPick) {
  el.innerHTML = Object.entries(options)
    .map(([k, v], i) => `<button class="tab" role="tab" data-k="${k}" aria-selected="${i === 0}">${v}</button>`).join("");
  el.addEventListener("click", (e) => {
    const b = e.target.closest(".tab");
    if (!b) return;
    el.querySelectorAll(".tab").forEach((t) => t.setAttribute("aria-selected", t === b));
    onPick(b.dataset.k);
  });
  onPick(Object.keys(options)[0]);
}

function renderResults(summary, corpus) {
  const s = summary[corpus];
  const best = MODES.reduce((a, m) => (s[m]["mrr@5"] > s[a]["mrr@5"] ? m : a));
  const bar = (v, l) => `<div class="bar" data-l="${l}"><span style="width:${(v * 100).toFixed(0)}%"></span>${v.toFixed(2)}</div>`;
  $("#results-table").innerHTML =
    `<div class="row head"><span>Mode (n=${s.n})</span><span>Recall@5</span><span>MRR@5</span></div>` +
    MODES.map((m) => `<div class="row${m === best ? " best" : ""}"><span class="mode">${MODE_NAMES[m]}</span>` +
      `${bar(s[m]["recall@5"], "R@5")}${bar(s[m]["mrr@5"], "MRR")}</div>`).join("");
}

function answerHtml(ex, chunks) {
  // One [n] marker per sentence (or list item), listing its sources; n = position in the answer's top 5.
  const order = ex.retrieved["hybrid+rerank"];
  const a = ex.answer;
  const fences = [...a.matchAll(/```[\s\S]*?```/g)].map((m) => [m.index, m.index + m[0].length]);
  const inCode = (i) => fences.some(([s, e]) => i > s && i < e);
  const sentenceEnd = (i) => {
    const re = /[.!?](?=\s|$)|\n/g;
    re.lastIndex = Math.max(0, i - 1); // a span that ends on its own "." belongs to that sentence
    for (let m; (m = re.exec(a)); ) if (!inCode(m.index)) return m[0] === "\n" ? m.index : m.index + 1;
    return a.length;
  };
  const ends = {};
  for (const c of ex.citations) {
    if (inCode(c.end)) continue;
    const at = sentenceEnd(c.end);
    (ends[at] ||= new Set());
    c.sources.forEach((id) => ends[at].add(order.indexOf(id) + 1));
  }
  let text = a;
  for (const end of Object.keys(ends).map(Number).sort((x, y) => y - x)) {
    const nums = [...ends[end]].filter((n) => n > 0).sort();
    if (nums.length) text = text.slice(0, end) + `@@C${nums.join("-")}@@` + text.slice(end);
  }
  // Cohere collapses runs of spaces, so code in answers loses its indentation: restore it from the
  // source chunks, matching each code line by its trimmed text.
  const indent = new Map();
  for (const id of order) for (const line of chunks[id].text.split("\n"))
    if (line.trim() && !indent.has(line.trim())) indent.set(line.trim(), line.match(/^\s*/)[0]);
  text = text.replace(/```[^\n]*\n[\s\S]*?```/g, (block) =>
    block.split("\n").map((l) => (indent.get(l.trim()) ?? "") + l.trim()).join("\n"));
  return md(text).replace(/@@C([\d-]+)@@/g, (_, nums) =>
    `<button class="cite" data-src="${nums.split("-")[0]}" title="Show source">[${nums.replace(/-/g, ",")}]</button>`);
}

function sourceHtml(chunks, id, label) {
  const c = chunks[id];
  return `<div class="source"><header>${esc(label)} · <a href="${esc(c.url)}" target="_blank" rel="noopener">${esc(c.title)}</a>` +
    `${c.section ? " › " + esc(c.section) : ""}</header><div class="text">${md(c.text.split("\n\n").slice(1).join("\n\n"))}</div></div>`;
}

function renderDetail(data, ex) {
  const short = (id) => { const c = data.chunks[id]; return c.title + (c.section ? " › " + c.section.split(" > ").pop() : ""); };
  const check = ex.uncited.length
    ? `<div class="check warn"><strong>Claim check: ${ex.uncited.length} sentence${ex.uncited.length > 1 ? "s" : ""} without a source.</strong>` +
      `<ul>${ex.uncited.map((s) => `<li>${esc(s)}</li>`).join("")}</ul></div>`
    : `<div class="check ok"><strong>Claim check passed:</strong> every sentence is covered by a citation.</div>`;
  const modes = MODES.map((m) => {
    const r = ex.ranks[m];
    return `<div class="mode-col"><h4>${MODE_NAMES[m]}</h4><div class="rank">${r ? "correct chunk at #" + r : "correct chunk not in top 5"}</div>` +
      `<ol>${ex.retrieved[m].map((id, i) => `<li class="${r === i + 1 ? "hit" : ""}"><button data-chunk="${esc(id)}">${esc(short(id))}</button></li>`).join("")}</ol></div>`;
  }).join("");
  $("#detail").innerHTML =
    `<h3>${esc(ex.question)}</h3>` +
    `<p class="meta">${CORPORA[ex.corpus]} · labelled source: <a href="${esc(ex.url)}" target="_blank" rel="noopener">${esc(ex.url.replace(/^https:\/\//, ""))}</a></p>` +
    `<div class="answer">${answerHtml(ex, data.chunks)}</div>${check}<div id="source-slot"></div>` +
    `<p class="subhead">Top 5 per retriever (highlight = correct chunk)</p><div class="modes">${modes}</div>`;
  $("#detail").onclick = (e) => {
    const cite = e.target.closest(".cite"), row = e.target.closest("[data-chunk]");
    if (cite) {
      const n = Number(cite.dataset.src);
      $("#source-slot").innerHTML = sourceHtml(data.chunks, ex.retrieved["hybrid+rerank"][n - 1], `Source [${n}]`);
    } else if (row) {
      $("#source-slot").innerHTML = sourceHtml(data.chunks, row.dataset.chunk, "Retrieved chunk");
      $("#source-slot").scrollIntoView({ behavior: "smooth", block: "nearest" });
    }
  };
  searchMap.select(ex);
}

function renderList(data, corpus) {
  const list = data.examples.filter((e) => corpus === "all" || e.corpus === corpus);
  const flag = (e) => e.ranks["hybrid+rerank"] ? `rerank #${e.ranks["hybrid+rerank"]}` : "missed by rerank";
  $("#qlist").innerHTML = list.map((e, i) =>
    `<li><button data-i="${i}" aria-current="${i === 0}">${esc(e.question)}<span class="flag">${CORPORA[e.corpus]} · ${flag(e)}` +
    `${e.uncited.length ? " · " + e.uncited.length + " uncited" : ""}</span></button></li>`).join("");
  $("#qlist").onclick = (ev) => {
    const b = ev.target.closest("button");
    if (!b) return;
    $("#qlist").querySelectorAll("button").forEach((x) => x.setAttribute("aria-current", x === b));
    searchMap.stop();
    renderDetail(data, list[Number(b.dataset.i)]);
  };
  renderDetail(data, list[0]);
}

// Charts are defined below; this runs after the whole file has loaded.
window.addEventListener("DOMContentLoaded", () => Promise.all(
  ["data/showcase.json", "data/map.json"].map((u) => fetch(u).then((r) => r.json()))
).then(([data, map]) => {
  const best = data.summary.all["hybrid+rerank"];
  $("#stats").innerHTML = [
    ["Doc pages", "574", "Kubernetes concept/task pages and LangChain Python docs, cleaned of template markup."],
    ["Chunks", "7,353", "Split at headings into ~1,500-character chunks, each embedded and BM25-indexed."],
    ["Eval questions", data.summary.all.n, "60 per corpus, each labelled with its source page and a verbatim answer quote."],
    ["Best recall@5", best["recall@5"].toFixed(2), "Hybrid + rerank: share of questions with the labelled chunk in the top 5."],
  ].map(([k, v, tip]) => `<div class="stat" tabindex="0"><dt>${k}</dt><dd>${v}</dd><dd class="tipcard" role="tooltip">${tip}</dd></div>`).join("");
  tabs($("#corpus-tabs"), CORPORA, (k) => { renderResults(data.summary, k); renderRanks(data.ranks, k); });
  searchMap.init(map, data);
  tabs($("#example-tabs"), CORPORA, (k) => renderList(data, k));
}));

/* ---------- charts ---------- */
const RANK_STEPS = [ // sequential, one hue: brighter = better rank (on the navy band)
  { key: 1, label: "#1", color: "#c3caff", dark: true }, { key: 2, label: "#2", color: "#97a3fb", dark: true },
  { key: 3, label: "#3", color: "#7383f6" }, { key: 4, label: "#4", color: "#5568ec" },
  { key: 5, label: "#5", color: "#4357d4" }, { key: null, label: "missed", color: "#5b6375" },
];
const CORPUS_COLORS = ["#4056f4", "#eb6834"]; // validated pair (light surface, all pairs)
const tip = () => $("#tip");

function showTip(html, x, y, host) {
  const t = tip(), r = host.getBoundingClientRect(), wrap = $(".map-wrap").getBoundingClientRect();
  t.innerHTML = html;
  t.hidden = false;
  const left = Math.min(x - wrap.left + 14, wrap.width - t.offsetWidth - 4);
  t.style.left = `${Math.max(4, left)}px`;
  t.style.top = `${y - wrap.top + 14}px`;
}

function renderRanks(rows, corpus) {
  const sub = rows.filter((r) => corpus === "all" || r.corpus === corpus);
  $("#rank-legend").innerHTML = RANK_STEPS.map((s) => `<li><i style="background:${s.color}"></i>${s.label}</li>`).join("");
  $("#rank-chart").innerHTML = MODES.map((m) => {
    const segs = RANK_STEPS.map((s) => {
      const n = sub.filter((r) => r[m] === s.key).length;
      if (!n) return "";
      const pct = (100 * n) / sub.length;
      const text = pct >= 9 ? `${s.label} ${pct.toFixed(0)}%` : "";
      return `<div class="seg${s.dark ? "" : " light-text"}" style="flex:${n};background:${s.color}" ` +
        `title="${MODE_NAMES[m]}: ${n} of ${sub.length} questions ${s.key ? "at " + s.label : "missed"} (${pct.toFixed(1)}%)">${text}</div>`;
    }).join("");
    return `<div class="rank-row" role="img" aria-label="${MODE_NAMES[m]} rank distribution"><span class="mode">${MODE_NAMES[m]}</span><div class="stack">${segs}</div></div>`;
  }).join("");
}

const STILL = matchMedia("(prefers-reduced-motion: reduce)").matches;
const ease = (t) => (t < 0.5 ? 4 * t * t * t : 1 - (-2 * t + 2) ** 3 / 2); // ease-in-out cubic
const clamp01 = (t) => Math.max(0, Math.min(1, t));
const TOUR = ["bm25", "vector", "hybrid", "hybrid+rerank"]; // autoplay: watch results improve, then next question
const MAP_MODES = { "hybrid+rerank": "Hybrid + rerank", hybrid: "Hybrid", vector: "Vector", bm25: "BM25" };

const searchMap = {
  data: null, ex: null, mode: "hybrid+rerank", pts: [], rings: null, anim: null, born: 0,
  yaw: 0.6, pitch: -0.35, drag: null,
  init(map, showcase) {
    this.data = map;
    // centre the 0..1000 cube on the origin: [-1, 1] on each axis
    this.xyz = map.points.map(([x, y, z]) => [(x - 500) / 500, (y - 500) / 500, (z - 500) / 500]);
    this.labels = map.labels.map((l) => ({ ...l, p: [(l.x - 500) / 500, (l.y - 500) / 500, (l.z - 500) / 500] }));
    const c = $("#map");
    $("#map-legend").innerHTML =
      `<li><i style="background:${CORPUS_COLORS[0]}"></i>Kubernetes chunk</li><li><i style="background:${CORPUS_COLORS[1]}"></i>LangChain chunk</li>` +
      `<li><i class="ring"></i>retrieved (number = rank)</li><li><i class="ring dash"></i>correct chunk</li>` +
      `<li class="muted">drag to rotate</li>`;
    this.layout();
    tabs($("#map-modes"), MAP_MODES, (m) => { this.mode = m; this.retarget(); });
    const card = c.closest(".map-card");
    ["pointerdown", "keydown"].forEach((ev) => card.addEventListener(ev, () => this.stop()));
    if (!STILL) {
      let step = 0, i = 0;
      this.timer = setInterval(() => {
        step = (step + 1) % TOUR.length;
        if (step === 0) { i = (i + 1) % showcase.examples.length; this.ex = showcase.examples[i]; }
        this.setMode(TOUR[step]);
      }, 2200);
      this.setMode(TOUR[0]);
    }
    // drag to rotate
    c.addEventListener("pointerdown", (e) => { this.drag = [e.clientX, e.clientY, this.yaw, this.pitch]; c.setPointerCapture(e.pointerId); });
    c.addEventListener("pointermove", (e) => {
      if (!this.drag) return this.hover(e);
      const [x0, y0, yaw0, pitch0] = this.drag;
      this.yaw = yaw0 + (e.clientX - x0) * 0.008;
      this.pitch = Math.max(-1.3, Math.min(1.3, pitch0 + (e.clientY - y0) * 0.008));
      this.kick();
    });
    c.addEventListener("pointerup", () => (this.drag = null));
    c.addEventListener("mouseenter", () => this.stop()); // hovering pauses the tour so tooltips are readable
    c.addEventListener("mouseleave", () => (tip().hidden = true));
    window.addEventListener("resize", () => { this.layout(); this.kick(); });
    // animate only while the map is on screen
    new IntersectionObserver(([e]) => { this.visible = e.isIntersecting; this.kick(); }).observe(c);
  },
  select(ex) { this.ex = ex; this.retarget(); },
  setMode(m) {
    this.mode = m;
    $("#map-modes").querySelectorAll(".tab").forEach((t) => t.setAttribute("aria-selected", t.dataset.k === m));
    this.retarget();
  },
  stop() { clearInterval(this.timer); this.spinning = false; },
  spinning: !STILL,

  layout() {
    const c = $("#map");
    if (!c.clientWidth) return;
    const dpr = window.devicePixelRatio || 1;
    Object.assign(this, { W: c.clientWidth, H: c.clientHeight, dpr });
    c.width = this.W * dpr; c.height = this.H * dpr;
  },
  project([x, y, z], spread = 1) { // rotate (yaw, then pitch), then perspective; returns [sx, sy, scale, depth]
    x *= spread; y *= spread; z *= spread;
    const cy = Math.cos(this.yaw), sy = Math.sin(this.yaw), cp = Math.cos(this.pitch), sp = Math.sin(this.pitch);
    const x1 = x * cy - z * sy, z1 = x * sy + z * cy;
    const y2 = y * cp - z1 * sp, z2 = y * sp + z1 * cp;
    const f = 3.2, s = f / (f + z2), R = Math.min(this.W, this.H) * 0.5;
    return [this.W / 2 + x1 * s * R, this.H / 2 + y2 * s * R, s, z2];
  },
  focus() { return this.ex ? (this.ex.corpus === "langchain" ? 1 : 0) : -1; },
  target() {
    const at = (id) => this.xyz[this.data.index[id]];
    return { gold: at(this.ex.source_id), ring: this.ex.retrieved[this.mode].map(at) };
  },
  retarget() { // glide (in 3D) from wherever the rings are now to the new targets
    if (!this.ex || !this.xyz) return;
    const to = this.target(), now = performance.now();
    // first time: the rings burst out of the correct chunk
    const from = this.rings ? this.current(now) : { gold: to.gold, ring: to.ring.map(() => to.gold) };
    this.anim = { from, to, t0: now, fromFocus: this.anim ? this.anim.toFocus : this.focus(), toFocus: this.focus() };
    this.rings = to;
    const r = this.ex.ranks[this.mode];
    $("#map-caption").textContent = `${MODE_NAMES[this.mode]} for "${this.ex.question}" — ` +
      (r ? `the correct chunk (dashed ring) is result #${r}.` : "the correct chunk (dashed ring) is not in its top 5.");
    this.kick();
  },
  current(now) { // interpolated 3D positions; rank i starts 70 ms after rank i-1
    const a = this.anim;
    if (!a || STILL) return this.rings;
    const lerp = (p, q, t) => p.map((v, k) => v + (q[k] - v) * t);
    const t = (i) => ease(clamp01((now - a.t0 - i * 70) / 750));
    return { gold: lerp(a.from.gold, a.to.gold, t(0)), ring: a.to.ring.map((q, i) => lerp(a.from.ring[i] || a.from.gold, q, t(i))) };
  },
  kick() { // (re)start the frame loop; with reduced motion it draws one frame per change
    if (this.raf || !this.xyz || !this.W) return;
    const tick = () => {
      this.raf = null;
      this.frame(performance.now()); // one clock for everything (retarget also uses performance.now)
      if (this.visible && !STILL) this.raf = requestAnimationFrame(tick);
    };
    this.raf = requestAnimationFrame(tick);
  },
  frame(now) {
    const g = $("#map").getContext("2d"), { W, H, dpr } = this, a = this.anim;
    if (!this.born) this.born = now;
    const dt = this.last ? now - this.last : 0;
    this.last = now;
    if (this.spinning && !this.drag) this.yaw += dt * 0.00012; // slow turntable spin
    g.setTransform(dpr, 0, 0, dpr, 0, 0);
    g.clearRect(0, 0, W, H);
    const intro = STILL ? 1 : ease(clamp01((now - this.born) / 1400)); // big-bang: the cloud expands from the centre
    const fade = !a || STILL ? 1 : clamp01((now - a.t0) / 500);
    const focus = this.focus(), from = a ? a.fromFocus : focus;
    const weight = (corpus) => { // the other corpus fades back; a corpus switch cross-fades
      const w = (f) => (f === -1 || corpus === f ? 1 : 0.3);
      return w(from) + (w(focus) - w(from)) * fade;
    };
    // points: batch into (corpus x 4 depth bands) so near dots are brighter and bigger
    this.pts = new Array(this.xyz.length);
    const bands = [[], [], [], [], [], [], [], []];
    this.xyz.forEach((p, i) => {
      const [x, y, s, z] = this.project(p, 0.15 + 0.85 * intro);
      const corpus = this.data.points[i][3];
      this.pts[i] = [x, y, corpus, this.data.points[i][4], z]; // z: depth, for hover picking
      const band = Math.max(0, Math.min(3, Math.floor((z + 1.2) / 0.6)));
      bands[corpus * 4 + band].push(x, y, s);
    });
    bands.forEach((list, k) => {
      const corpus = k >> 2, band = k & 3;
      g.globalAlpha = intro * weight(corpus) * [0.85, 0.62, 0.42, 0.26][band];
      g.fillStyle = CORPUS_COLORS[corpus];
      g.beginPath();
      for (let j = 0; j < list.length; j += 3) { const r = 1.25 * list[j + 2]; g.rect(list[j] - r, list[j + 1] - r, 2 * r, 2 * r); }
      g.fill();
    });
    // topic labels follow the rotation; skip any that would overlap a nearer one
    g.font = "11px 'Fragment Mono', monospace"; g.textAlign = "center";
    const placed = [];
    this.labels.map((l) => ({ l, q: this.project(l.p, 0.15 + 0.85 * intro) })).sort((u, v) => u.q[3] - v.q[3])
      .forEach(({ l, q }) => {
        const t = l.text.toUpperCase(), w = g.measureText(t).width + 8;
        const x = Math.min(Math.max(q[0], w / 2 + 2), W - w / 2 - 2), y = q[1];
        const box = [x - w / 2, y - 9, x + w / 2, y + 5];
        if (placed.some((o) => box[0] < o[2] && box[2] > o[0] && box[1] < o[3] && box[3] > o[1])) return;
        placed.push(box);
        g.globalAlpha = intro * clamp01(1.15 - (q[3] + 1) / 2.4) * weight(l.corpus === "langchain" ? 1 : 0);
        g.fillStyle = "rgba(255,255,255,.85)"; g.fillRect(box[0], box[1], w, 14);
        g.fillStyle = "#525252"; g.fillText(t, x, y + 2);
      });
    if (!this.ex || !this.rings) { g.globalAlpha = 1; return; }
    const cur = this.current(now), gold = this.project(cur.gold), ring = cur.ring.map((p) => this.project(p));
    g.globalAlpha = intro;
    if (!STILL) for (const off of [0, 1200]) { // search ping: two sonar ripples from the correct chunk
      const t = ((now + off) % 2400) / 2400;
      g.beginPath(); g.arc(gold[0], gold[1], (14 + t * 80) * gold[2], 0, 2 * Math.PI);
      g.strokeStyle = `rgba(64,86,244,${0.35 * (1 - t)})`; g.lineWidth = 1.5; g.stroke();
    }
    g.strokeStyle = "rgba(20,20,20,.3)"; g.lineWidth = 1;
    for (const p of ring) { g.beginPath(); g.moveTo(gold[0], gold[1]); g.lineTo(p[0], p[1]); g.stroke(); }
    g.setLineDash([4, 3]); g.lineDashOffset = STILL ? 0 : -now / 60; // the dashed ring slowly turns
    g.lineWidth = 2; g.strokeStyle = "#141414";
    g.beginPath(); g.arc(gold[0], gold[1], 13 * gold[2], 0, 2 * Math.PI); g.stroke();
    g.setLineDash([]);
    ring.map((p, i) => [p, i]).sort((u, v) => v[0][3] - u[0][3]).forEach(([p, i]) => { // far rings first
      const r = 7 * p[2];
      g.beginPath(); g.arc(p[0], p[1], r, 0, 2 * Math.PI);
      g.fillStyle = "#fff"; g.fill(); // surface ring keeps overlapping marks apart
      g.lineWidth = 2; g.strokeStyle = "#141414"; g.stroke();
      g.fillStyle = "#141414"; g.font = `500 ${Math.round(10 * p[2])}px Inter, sans-serif`;
      g.fillText(String(i + 1), p[0], p[1] + 3.5 * p[2]);
    });
    g.globalAlpha = 1;
  },
  hover(e) {
    const c = $("#map"), b = c.getBoundingClientRect(), mx = e.clientX - b.left, my = e.clientY - b.top;
    let best = -1, bz = Infinity; // within an 8px hit radius, the dot nearest the viewer wins
    this.pts.forEach(([x, y, , , z], i) => { if ((x - mx) ** 2 + (y - my) ** 2 < 64 && z < bz) { bz = z; best = i; } });
    if (best < 0) { tip().hidden = true; return; }
    const [, , corpus, page] = this.pts[best];
    const id = Object.keys(this.data.index).find((k) => this.data.index[k] === best);
    const rank = this.ex && id ? this.ex.retrieved[this.mode].indexOf(id) + 1 : 0;
    const extra = [rank ? `${MODE_NAMES[this.mode]} result #${rank}` : "", this.ex && id === this.ex.source_id ? "correct chunk" : ""]
      .filter(Boolean).join(" · ");
    showTip(`<b>${esc(this.data.pages[page])}</b><span class="t2">${corpus ? "LangChain" : "Kubernetes"}${extra ? " · " + extra : ""}</span>`,
      e.clientX, e.clientY, c);
  },
};
