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
    renderDetail(data, list[Number(b.dataset.i)]);
  };
  renderDetail(data, list[0]);
}

fetch("data/showcase.json").then((r) => r.json()).then((data) => {
  const best = data.summary.all["hybrid+rerank"];
  $("#stats").innerHTML = [["Doc pages", "574"], ["Chunks", "7,353"], ["Eval questions", data.summary.all.n],
    ["Best recall@5", best["recall@5"].toFixed(2)]].map(([k, v]) => `<div><dt>${k}</dt><dd>${v}</dd></div>`).join("");
  tabs($("#corpus-tabs"), CORPORA, (k) => renderResults(data.summary, k));
  tabs($("#example-tabs"), CORPORA, (k) => renderList(data, k));
});
