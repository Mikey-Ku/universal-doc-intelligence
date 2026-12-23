// Renders site/data.json (built by scripts/build_demo.py from the committed eval run).
// No API calls: every answer, page and verdict shown here is stored output.
"use strict";

const $ = (sel) => document.querySelector(sel);

function el(tag, attrs = {}, ...kids) {
  const node = document.createElement(tag);
  for (const [k, v] of Object.entries(attrs)) {
    if (v === null || v === undefined || v === false) continue;
    if (k === "class") node.className = v;
    else if (k === "text") node.textContent = v;
    else if (k.startsWith("on")) node.addEventListener(k.slice(2), v);
    else node.setAttribute(k, v === true ? "" : v);
  }
  for (const kid of kids.flat()) {
    if (kid === null || kid === undefined || kid === false) continue;
    node.append(kid instanceof Node ? kid : document.createTextNode(String(kid)));
  }
  return node;
}

const VERDICT = { correct: "correct", partial: "partial", incorrect: "incorrect" };
const fmt = (n, d = 1) => Number(n).toFixed(d);

let DATA = null;
let docFilter = "all";
let current = null;

function docById(id) {
  return DATA.docs.find((d) => d.id === id);
}

function pageLink(doc, page, cls, label) {
  if (doc.pdf_url) {
    return el("a", {
      class: cls, href: `${doc.pdf_url}#page=${page}`, target: "_blank", rel: "noopener",
      title: `Open page ${page} of the source PDF`,
    }, label);
  }
  return el("span", { class: cls, title: `Synthetic page ${page} of the HTML filing` }, label);
}

// Turn "[p.23]" or "[p.<1>, p.<38>]" into page chips. Brackets without "p" (e.g. a
// paper's reference "[32]") are left as text, matching the eval's citation parser.
function withCitations(text, doc) {
  const out = [];
  const re = /\[([^\]]*?p\.?\s*<?\d+[^\]]*)\]/g;
  let last = 0;
  let m;
  while ((m = re.exec(text)) !== null) {
    out.push(text.slice(last, m.index));
    const pages = [...m[1].matchAll(/p\.?\s*<?(\d+)/g)].map((x) => Number(x[1]));
    for (const p of pages) out.push(pageLink(doc, p, "cite", `p.${p}`));
    last = re.lastIndex;
  }
  out.push(text.slice(last));
  return out;
}

function kpis() {
  const o = DATA.overall;
  const c = DATA.check;
  const n = o.n_questions;
  const tile = (k, v, sub, lead) =>
    el("div", { class: `kpi${lead ? " lead" : ""}` },
      el("div", { class: "k", text: k }), el("div", { class: "v" }, ...v),
      el("div", { class: "sub", text: sub }));
  $("#kpis").replaceChildren(
    tile("Answer score with retrieval",
      [`${fmt(o.rag_accuracy_pct)}%`, el("span", { class: "vs", text: `vs ${fmt(o.baseline_accuracy_pct)}% without` })],
      `${n} questions, gpt-4o-mini judge, a partial answer counts half`, true),
    tile("Fully correct answers",
      [`${c.verdicts.rag.correct}`, el("span", { class: "of", text: `/${n}` }),
        el("span", { class: "vs", text: `vs ${c.verdicts.baseline.correct}/${n} without` })],
      `${fmt(c.rag_strict_correct_pct)}% vs ${fmt(c.baseline_strict_correct_pct)}%, counting only "correct"`),
    tile("Gold page in the top 5",
      [`${fmt(o.retrieval_hit_rate_pct)}%`],
      `${c.retrieval_hits} of ${c.retrieval_scored} answerable questions, hybrid retrieval`),
    tile("Citations on pages it was shown",
      [`${c.citations_supported}`, el("span", { class: "of", text: `/${c.answers_with_citations}` })],
      "answers that cite a page; none cites one it never saw"),
    tile("Unanswerable questions declined",
      [`${c.unanswerable_declined}`, el("span", { class: "of", text: `/${c.unanswerable}` })],
      `only ${c.unanswerable} probes, too few to call it a rate`),
  );
}

function filters() {
  const opts = [{ id: "all", short: "All" }, ...DATA.docs];
  $("#doc-filter").replaceChildren(...opts.map((d) =>
    el("button", {
      type: "button", "aria-pressed": String(d.id === docFilter),
      onclick: () => { docFilter = d.id; filters(); list(); },
    }, d.short)));
}

function list() {
  const rows = DATA.rows.filter((r) => docFilter === "all" || r.doc_id === docFilter);
  $("#questions").replaceChildren(...rows.map((r) => {
    const d = docById(r.doc_id);
    return el("li", {},
      el("button", {
        type: "button", "aria-current": String(r.id === current),
        onclick: () => select(r.id, true),
      },
      el("i", { class: `dot ${VERDICT[r.rag_verdict]}`, "aria-label": `judge: ${r.rag_verdict}` }),
      el("span", {}, r.question,
        el("span", { class: "meta", text: `${d.short} · ${r.answerable ? r.category : "unanswerable"}` }))));
  }));
}

function detail(r) {
  const d = docById(r.doc_id);
  const gold = new Set(r.gold_pages || []);
  const cited = new Set(r.cited_pages || []);
  const pages = (r.retrieved_pages || []).map((p, i) =>
    el("div", { class: `page${gold.has(p) ? " gold" : ""}${cited.has(p) ? " cited" : ""}` },
      `rank ${i + 1}`, pageLink(d, p, "", el("b", { text: `p.${p}` }))));

  $("#detail").replaceChildren(
    el("div", { class: "crumb" },
      el("span", { class: "pill", text: d.title }),
      el("span", { text: r.answerable ? r.category : "unanswerable by design" }),
      el("code", { text: r.id })),
    el("h2", { class: "q", text: r.question }),
    el("div", { class: "answers" },
      el("div", { class: "tile rag" },
        el("div", { class: "label" }, el("b", { text: "With retrieval" }),
          el("span", { class: `pill ${VERDICT[r.rag_verdict]}`, text: `judge: ${r.rag_verdict}` })),
        el("p", {}, ...withCitations(r.rag_answer, d)),
        el("div", { class: "why", text: `Judge: ${r.rag_reason}` })),
      el("div", { class: "tile base" },
        el("div", { class: "label" }, el("b", { text: "No retrieval, same model" }),
          el("span", { class: `pill ${VERDICT[r.baseline_verdict]}`, text: `judge: ${r.baseline_verdict}` })),
        el("p", { text: r.baseline_answer }))),
    el("div", { class: "expected" }, el("b", { text: "Reference answer: " }), r.expected_answer),
    el("h3", { class: "section-h", text: "Pages retrieved (hybrid, top 5, in rank order)" }),
    el("div", { class: "pages" }, pages),
    el("div", { class: "legend" },
      el("span", {}, el("i", { class: "g" }), "contains the answer (gold)"),
      el("span", {}, el("i", { class: "c" }), "cited in the answer (red number)"),
      gold.size === 0 ? el("span", { text: "No gold page: the right answer is to decline." }) : null),
    el("div", { class: "facts" },
      fact("Retrieval", r.retrieval_hit === null ? "n/a" : r.retrieval_hit ? "hit" : "miss"),
      fact("Faithfulness", r.faithfulness === null ? "n/a" : fmt(r.faithfulness, 1)),
      fact("Latency", `${fmt(r.latency_s, 2)} s`),
      fact("Generation cost", `$${Number(r.rag_cost_usd).toFixed(5)}`)),
  );
}

function fact(k, v) {
  return el("div", { class: "fact" }, el("div", { class: "k", text: k }), el("div", { class: "v", text: v }));
}

function strategies() {
  const s = DATA.sweep;
  $("#sweep-sub").textContent = `gold page in the top ${s.top_k}, 31 answerable questions`;
  $("#strategies").replaceChildren(...s.strategies.map((x) =>
    el("div", { class: `strat${x.label === "hybrid" ? " best" : ""}` },
      el("span", { class: "name", text: x.label === "hybrid" ? "hybrid (default)" : x.label }),
      el("div", { class: "bar", role: "img", "aria-label": `${x.label}: hit rate ${x.hit}%` },
        el("span", { style: `width:${x.hit}%` }), el("em", { text: `${fmt(x.hit)}%` })),
      el("span", { class: "row2",
        text: `score ${fmt(x.score)}%, ${fmt(x.latency, 2)} s per query` }))));
  const h = s.strategies.find((x) => x.label === "hybrid");
  $("#sig-note").textContent =
    `Hybrid vs dense: ${h.delta > 0 ? "+" : ""}${fmt(h.delta)} points of answer score, ` +
    `paired bootstrap p = ${h.p}: not significant at 35 questions. The question set ` +
    `has to grow before this gap counts.`;
}

function checks() {
  const b = DATA.bm25_replay;
  const item = (on, head, text) =>
    el("li", {}, el("i", { class: `dot ${on ? "correct" : "off"}` }), el("span", {}, el("b", { text: head }), ` ${text}`));
  $("#checks").replaceChildren(
    item(true, "Scores rebuilt from the stored run.",
      `All numbers above, recomputed from the ${DATA.overall.n_questions} stored answers and verdicts. A drop fails the build.`),
    item(true, "BM25 retrieval replayed from source.",
      `Documents re-downloaded and re-indexed: ${b.hits} of ${b.n} hits, ${fmt(b.hit_rate)}%` +
      (b.hit_rate === b.leaderboard_hit_rate ? ", same as the leaderboard." : `, leaderboard ${fmt(b.leaderboard_hit_rate)}%.`)),
    item(true, "Lint and unit tests.", "Ruff and pytest, all mocked."),
    item(false, "Not on push: asking the model again.",
      "Worse answers or dense retrieval only show up in the live run, started by hand with an OpenAI key."),
  );
}

function select(id, fromClick) {
  const r = DATA.rows.find((x) => x.id === id) || DATA.rows[0];
  current = r.id;
  if (location.hash.slice(1) !== r.id) history.replaceState(null, "", `#${r.id}`);
  detail(r);
  list();
  const btn = document.querySelector('#questions button[aria-current="true"]');
  const ul = $("#questions");
  if (btn && !fromClick && ul.scrollHeight > ul.clientHeight) {
    // Centre the selected question inside its own list without scrolling the page.
    const offset = btn.getBoundingClientRect().top - ul.getBoundingClientRect().top;
    ul.scrollTop += offset - ul.clientHeight / 2 + btn.clientHeight / 2;
  }
  if (fromClick && window.matchMedia("(max-width: 760px)").matches) {
    $("#detail").scrollIntoView({ behavior: "smooth", block: "start" });
  }
}

async function main() {
  const res = await fetch("data.json");
  DATA = await res.json();
  $("#run-sha").textContent = DATA.run.git_sha;
  kpis();
  filters();
  strategies();
  checks();
  select(location.hash.slice(1) || "gtlb05", false);
}

main().catch((err) => {
  $("#detail").replaceChildren(el("p", { text: `Could not load data.json: ${err.message}` }));
});
