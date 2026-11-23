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
  $("#stats").innerHTML = [["Doc pages", "574"], ["Chunks", "7,353"], ["Eval questions", data.summary.all.n],
    ["Best recall@5", best["recall@5"].toFixed(2)]].map(([k, v]) => `<div><dt>${k}</dt><dd>${v}</dd></div>`).join("");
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

const searchMap = {
  data: null, ex: null, mode: "hybrid+rerank", pts: [], bgs: {}, rings: null, anim: null, born: 0,
  init(map, showcase) {
    this.data = map;
    const c = $("#map");
    $("#map-legend").innerHTML =
      `<li><i style="background:${CORPUS_COLORS[0]}"></i>Kubernetes chunk</li><li><i style="background:${CORPUS_COLORS[1]}"></i>LangChain chunk</li>` +
      `<li><i class="ring"></i>retrieved (number = rank)</li><li><i class="ring dash"></i>correct chunk</li>`;
    this.layout();
    tabs($("#map-modes"), { "hybrid+rerank": "Hybrid + rerank", hybrid: "Hybrid", vector: "Vector", bm25: "BM25" },
      (m) => { this.mode = m; this.retarget(); });
    const card = c.closest(".map-card");
    ["pointerdown", "keydown"].forEach((ev) => card.addEventListener(ev, () => this.stop()));
    c.addEventListener("mouseenter", () => this.stop());
    if (!STILL) {
      let i = 0;
      this.timer = setInterval(() => { i = (i + 1) % showcase.examples.length; this.select(showcase.examples[i]); }, 4000);
    }
    c.addEventListener("mousemove", (e) => this.hover(e));
    c.addEventListener("mouseleave", () => (tip().hidden = true));
    window.addEventListener("resize", () => { this.layout(); this.kick(); });
    // animate only while the map is on screen
    new IntersectionObserver(([e]) => { this.visible = e.isIntersecting; this.kick(); }).observe(c);
  },
  select(ex) { this.ex = ex; this.retarget(); },
  stop() { clearInterval(this.timer); },

  layout() { // screen positions + one cached background bitmap per focused corpus
    const c = $("#map");
    if (!c.clientWidth) return;
    const dpr = window.devicePixelRatio || 1, W = c.clientWidth, H = c.clientHeight, pad = 28;
    Object.assign(this, { W, H, dpr, bgs: {} });
    c.width = W * dpr; c.height = H * dpr;
    this.sx = (x) => pad + (x / 1000) * (W - 2 * pad);
    this.sy = (y) => pad + (y / 1000) * (H - 2 * pad);
    this.pts = this.data.points.map(([x, y, corpus, page]) => [this.sx(x), this.sy(y), corpus, page]);
    if (this.ex) { this.rings = this.target(); this.anim = null; } // snap after a resize
  },
  background(focus) {
    if (this.bgs[focus]) return this.bgs[focus];
    const b = document.createElement("canvas"), { W, H, dpr } = this;
    b.width = W * dpr; b.height = H * dpr;
    const g = b.getContext("2d");
    g.setTransform(dpr, 0, 0, dpr, 0, 0);
    for (const [x, y, corpus] of this.pts) { // the other corpus fades back
      g.globalAlpha = focus === -1 || corpus === focus ? 0.38 : 0.12;
      g.fillStyle = CORPUS_COLORS[corpus];
      g.fillRect(x - 1.2, y - 1.2, 2.4, 2.4);
    }
    g.globalAlpha = 1;
    g.font = "11px 'Fragment Mono', monospace";
    g.textAlign = "center";
    const placed = [];
    for (const l of this.data.labels) {
      const t = l.text.toUpperCase(), w = g.measureText(t).width + 8, y = this.sy(l.y);
      const x = Math.min(Math.max(this.sx(l.x), w / 2 + 2), W - w / 2 - 2); // keep labels inside the canvas
      const box = [x - w / 2, y - 9, x + w / 2, y + 5];
      if (placed.some((o) => box[0] < o[2] && box[2] > o[0] && box[1] < o[3] && box[3] > o[1])) continue;
      placed.push(box);
      g.fillStyle = "rgba(255,255,255,.85)";
      g.fillRect(box[0], box[1], w, 14);
      g.fillStyle = "#525252";
      g.fillText(t, x, y + 2);
    }
    return (this.bgs[focus] = b);
  },
  focus() { return this.ex ? (this.ex.corpus === "langchain" ? 1 : 0) : -1; },
  target() {
    const at = (id) => this.pts[this.data.index[id]].slice(0, 2);
    return { gold: at(this.ex.source_id), ring: this.ex.retrieved[this.mode].map(at) };
  },
  retarget() { // glide from wherever the rings are now to the new targets
    if (!this.ex || !this.pts.length) return;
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
  current(now) { // interpolated positions; rank i starts 70 ms after rank i-1
    const a = this.anim;
    if (!a || STILL) return this.rings;
    const lerp = (p, q, t) => [p[0] + (q[0] - p[0]) * t, p[1] + (q[1] - p[1]) * t];
    const t = (i) => ease(clamp01((now - a.t0 - i * 70) / 750));
    return { gold: lerp(a.from.gold, a.to.gold, t(0)), ring: a.to.ring.map((q, i) => lerp(a.from.ring[i] || a.from.gold, q, t(i))) };
  },
  kick() { // (re)start the frame loop; with reduced motion it draws one still frame
    if (this.raf || !this.pts.length) return;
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
    g.setTransform(dpr, 0, 0, dpr, 0, 0);
    g.clearRect(0, 0, W, H);
    // intro: the cloud fades in and settles; a corpus switch cross-fades the two backgrounds
    const intro = STILL ? 1 : ease(clamp01((now - this.born) / 1100));
    const fade = !a || STILL ? 1 : clamp01((now - a.t0) / 500);
    const z = 0.94 + 0.06 * intro;
    g.save();
    g.translate(W / 2, H / 2); g.scale(z, z); g.translate(-W / 2, -H / 2);
    const switching = a && a.fromFocus !== a.toFocus && fade < 1;
    if (switching) { g.globalAlpha = intro * (1 - fade); g.drawImage(this.background(a.fromFocus), 0, 0, W, H); }
    g.globalAlpha = intro * (switching ? fade : 1);
    g.drawImage(this.background(this.focus()), 0, 0, W, H);
    g.restore();
    if (!this.ex || !this.rings) return;
    const { gold, ring } = this.current(now);
    g.globalAlpha = intro;
    if (!STILL) for (const off of [0, 1200]) { // search ping: two sonar ripples from the correct chunk
      const t = ((now + off) % 2400) / 2400;
      g.beginPath(); g.arc(gold[0], gold[1], 14 + t * 80, 0, 2 * Math.PI);
      g.strokeStyle = `rgba(64,86,244,${0.35 * (1 - t)})`; g.lineWidth = 1.5; g.stroke();
    }
    g.strokeStyle = "rgba(20,20,20,.28)"; g.lineWidth = 1;
    for (const p of ring) { g.beginPath(); g.moveTo(gold[0], gold[1]); g.lineTo(p[0], p[1]); g.stroke(); }
    g.setLineDash([4, 3]); g.lineDashOffset = STILL ? 0 : -now / 60; // the dashed ring slowly turns
    g.lineWidth = 2; g.strokeStyle = "#141414";
    g.beginPath(); g.arc(gold[0], gold[1], 13, 0, 2 * Math.PI); g.stroke();
    g.setLineDash([]);
    g.textAlign = "center";
    ring.forEach((p, i) => {
      g.beginPath(); g.arc(p[0], p[1], 7, 0, 2 * Math.PI);
      g.fillStyle = "#fff"; g.fill(); // surface ring keeps overlapping marks apart
      g.lineWidth = 2; g.strokeStyle = "#141414"; g.stroke();
      g.fillStyle = "#141414"; g.font = "500 10px Inter, sans-serif"; g.fillText(String(i + 1), p[0], p[1] + 3.5);
    });
    g.globalAlpha = 1;
  },
  hover(e) {
    const c = $("#map"), b = c.getBoundingClientRect(), mx = e.clientX - b.left, my = e.clientY - b.top;
    let best = -1, bd = 64; // 8px radius hit target
    this.pts.forEach(([x, y], i) => { const d = (x - mx) ** 2 + (y - my) ** 2; if (d < bd) { bd = d; best = i; } });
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
