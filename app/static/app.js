"use strict";
const $ = (s, r = document) => r.querySelector(s);
const FEATS = ["N", "P", "K", "temperature", "humidity", "ph", "rainfall"];
const LABEL = {N: "Nitrogen", P: "Phosphorus", K: "Potassium", temperature: "Temperature",
               humidity: "Humidity", ph: "Soil pH", rainfall: "Rainfall"};
const STEP = {N: 1, P: 1, K: 1, temperature: 0.1, humidity: 0.5, ph: 0.1, rainfall: 1};
const MODEL_LABEL = {real: "Real data", synthetic: "Synthetic data", hybrid: "Real + synthetic"};
let meta = null, last = null, bandCrop = null, sessionId = null;

/* ---------- helpers ---------- */
function el(tag, props = {}, ...kids) {
  const n = document.createElement(tag);
  for (const [k, v] of Object.entries(props)) {
    if (k === "class") n.className = v; else if (k === "text") n.textContent = v;
    else if (k.startsWith("on")) n.addEventListener(k.slice(2), v); else n.setAttribute(k, v);
  }
  for (const c of kids.flat()) if (c != null) n.append(c.nodeType ? c : document.createTextNode(c));
  return n;
}
async function api(path, body) {
  const r = await fetch(path, body ? {method: "POST", headers: {"Content-Type": "application/json"}, body: JSON.stringify(body)} : undefined);
  if (!r.ok) {
    let m = r.statusText;
    try { const j = await r.json(); m = typeof j.detail === "string" ? j.detail : j.detail.map(d => `${d.loc.slice(-1)}: ${d.msg}`).join("; "); } catch {}
    throw new Error(m);
  }
  return r.json();
}
const pct = (x, d = 0) => (x * 100).toFixed(d) + "%";
const fmt = v => (Math.round(v * 100) / 100).toString();

/* tiny, safe markdown: headings, bullets, **bold**, *italic* (everything is escaped first) */
function md(text) {
  const esc = s => s.replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;");
  const inline = s => esc(s).replace(/\*\*(.+?)\*\*/g, "<b>$1</b>").replace(/(^|[\s(])[*_](.+?)[*_](?=[\s).,;:]|$)/g, "$1<i>$2</i>");
  let html = "", inList = false;
  for (const line of text.split("\n")) {
    const h = line.match(/^#{1,4}\s+(.*)/), li = line.match(/^\s*[-*]\s+(.*)/);
    if (li) { if (!inList) { html += "<ul>"; inList = true; } html += `<li>${inline(li[1])}</li>`; continue; }
    if (inList) { html += "</ul>"; inList = false; }
    if (h) html += `<h4>${inline(h[1])}</h4>`; else if (line.trim()) html += `<p>${inline(line)}</p>`;
  }
  return html + (inList ? "</ul>" : "");
}

/* ---------- tabs ---------- */
document.querySelectorAll(".tabs button").forEach(b => b.addEventListener("click", () => {
  document.querySelectorAll(".tabs button").forEach(x => x.setAttribute("aria-selected", x === b));
  document.querySelectorAll(".view").forEach(v => v.hidden = v.id !== "view-" + b.dataset.view);
}));

/* ---------- gauges ---------- */
function buildGauges() {
  const root = $("#gauges");
  for (const f of FEATS) {
    const r = meta.ranges[f];
    const num = el("input", {class: "g-num", type: "number", id: "in-" + f, step: "any", min: r.min, max: r.max, required: "", "aria-label": LABEL[f]});
    const rng = el("input", {type: "range", id: "rg-" + f, min: r.min, max: r.max, step: STEP[f], "aria-label": LABEL[f] + " slider"});
    const band = el("div", {class: "band", id: "bd-" + f});
    const typ = el("span", {class: "typ", id: "ty-" + f});
    root.append(el("div", {class: "g", id: "g-" + f},
      el("div", {class: "g-top"}, el("label", {for: "in-" + f}, LABEL[f], r.unit ? el("small", {text: " " + r.unit}) : null), num),
      el("div", {class: "gauge"}, el("div", {class: "rail"}), band, rng),
      el("div", {class: "g-foot"}, el("span", {text: r.min}), typ, el("span", {text: r.max}))));
    num.addEventListener("input", () => { rng.value = num.value; refreshGauge(f); });
    rng.addEventListener("input", () => { num.value = rng.value; refreshGauge(f); });
  }
}
function setValues(v) {
  for (const f of FEATS) if (v[f] != null) { $("#in-" + f).value = fmt(v[f]); $("#rg-" + f).value = v[f]; }
  FEATS.forEach(refreshGauge);
}
function getValues() { const o = {}; for (const f of FEATS) o[f] = parseFloat($("#in-" + f).value); return o; }
function refreshGauge(f) {
  const r = meta.ranges[f], span = r.max - r.min, row = $("#g-" + f);
  if (!bandCrop) { $("#bd-" + f).style.width = "0"; $("#ty-" + f).textContent = ""; row.classList.remove("off"); return; }
  const p = meta.profiles[bandCrop].features[f], v = parseFloat($("#in-" + f).value);
  $("#bd-" + f).style.left = ((p.p10 - r.min) / span * 100) + "%";
  $("#bd-" + f).style.width = Math.max(1.2, (p.p90 - p.p10) / span * 100) + "%";
  $("#ty-" + f).textContent = `${bandCrop}: ${fmt(p.p10)}–${fmt(p.p90)}`;
  row.classList.toggle("off", !isNaN(v) && (v < p.p10 || v > p.p90));
}
function setBandCrop(c) { bandCrop = c; FEATS.forEach(refreshGauge); }

/* ---------- predict + render ---------- */
$("#form").addEventListener("submit", async e => {
  e.preventDefault(); $("#error").hidden = true;
  const btn = e.submitter || e.target.querySelector("button[type=submit]"); btn.disabled = true;
  try {
    last = await api("/api/v1/predict", getValues());
    setBandCrop(last.consensus.crop);
    renderResult(last);
  } catch (err) { $("#error").textContent = err.message; $("#error").hidden = false; }
  finally { btn.disabled = false; }
});

function renderResult(p) {
  const root = $("#result"); root.replaceChildren();
  root.append(el("div", {class: "pick"},
    el("div", {class: "crop", text: p.consensus.crop}),
    el("div", {class: "score", text: `${pct(p.consensus.score)} of the vote · ${Math.round(p.fit_score * 7)} of 7 inputs in its usual range`})));
  root.append(el("div", {class: "models"}, p.models.map(m =>
    el("div", {}, el("div", {class: "m", text: MODEL_LABEL[m.model]}), el("div", {class: "c", text: m.crop}),
      el("div", {class: "bar"}, el("i", {style: `width:${m.confidence * 100}%`})), el("div", {class: "hint", text: pct(m.confidence) + " confident"})))));
  if (p.warnings.length) root.append(el("div", {class: "warn"}, p.warnings.map(w => el("p", {text: w}))));
  const rank = el("div", {class: "rank"}, el("h3", {text: "Other candidates"}), el("p", {class: "hint", text: "Select one to see its usual ranges on the gauges."}));
  p.ranking.forEach(r => {
    const b = el("button", {type: "button", "aria-pressed": r.crop === bandCrop},
      el("span", {class: "nm", text: r.crop}), el("span", {class: "track"}, el("i", {style: `width:${r.score * 100}%`})), el("span", {class: "pc", text: pct(r.score)}));
    b.addEventListener("click", () => { setBandCrop(r.crop); rank.querySelectorAll("button").forEach(x => x.setAttribute("aria-pressed", x === b)); });
    rank.append(b);
  });
  root.append(rank);
  const out = el("div", {class: "md", id: "explain-out"});
  const btn = el("button", {class: "btn ghost", type: "button", text: "Explain this with AI"});
  btn.addEventListener("click", () => explain(btn, out));
  root.append(el("div", {class: "explain"}, el("h3", {text: "Advice"}), btn, out));
}

async function explain(btn, out) {
  btn.disabled = true; out.textContent = ""; out.classList.add("cursor");
  let text = "", by = "";
  try {
    const r = await fetch("/api/v1/advice/stream", {method: "POST", headers: {"Content-Type": "application/json"}, body: JSON.stringify(last.inputs)});
    if (!r.ok) throw new Error((await r.json()).detail?.[0]?.msg || r.statusText);
    const reader = r.body.getReader(), dec = new TextDecoder(); let buf = "";
    for (;;) {
      const {value, done} = await reader.read(); if (done) break;
      buf += dec.decode(value, {stream: true});
      let i;
      while ((i = buf.indexOf("\n\n")) >= 0) {
        const block = buf.slice(0, i); buf = buf.slice(i + 2);
        const ev = (block.match(/^event: (.*)$/m) || [])[1], data = (block.match(/^data: (.*)$/m) || [])[1];
        if (!data) continue;
        const j = JSON.parse(data);
        if (ev === "done") by = j.generated_by; else { text += j.token; out.innerHTML = md(text); }
      }
    }
    out.append(el("p", {class: "src", text: `Written by: ${by}. Decision support only; confirm with a soil test and a local agronomist.`}));
  } catch (err) { out.textContent = "Could not get advice: " + err.message; }
  finally { out.classList.remove("cursor"); btn.disabled = false; btn.textContent = "Explain again"; }
}

/* ---------- natural-language input ---------- */
$("#btn-parse").addEventListener("click", async () => {
  const text = $("#nl-text").value.trim(), note = $("#parse-note");
  if (text.length < 3) { note.textContent = "Type a description first."; return; }
  note.textContent = "Reading…";
  try {
    const r = await api("/api/v1/parse", {text});
    setValues(r.values);
    const bits = [`Filled ${7 - r.missing.length} of 7 (${r.generated_by})`];
    if (r.missing.length) bits.push("still needed: " + r.missing.join(", "));
    if (r.out_of_range.length) bits.push("outside valid range: " + r.out_of_range.join(", "));
    note.textContent = bits.join(" · ");
  } catch (err) { note.textContent = err.message; }
});

/* ---------- chat ---------- */
function addMsg(kind, text, tools) {
  const m = el("div", {class: "msg " + kind});
  if (kind === "bot") m.innerHTML = md(text); else m.textContent = text;
  if (tools && tools.length) m.append(el("div", {class: "tools", text: "Used: " + tools.join(", ")}));
  $("#log").append(m); m.scrollIntoView({block: "end"}); return m;
}
async function sendChat(text) {
  addMsg("user", text);
  const wait = addMsg("bot", "…");
  try {
    const r = await api("/api/v1/chat", {message: text, session_id: sessionId});
    sessionId = r.session_id; wait.remove(); addMsg("bot", r.reply, r.tools_used);
  } catch (err) { wait.textContent = "Error: " + err.message; }
}
$("#chat-form").addEventListener("submit", e => {
  e.preventDefault(); const i = $("#chat-input"), t = i.value.trim(); if (!t) return; i.value = ""; sendChat(t);
});
["N 90, P 42, K 43, temperature 21, humidity 82, pH 6.5, rainfall 203",
 "What does coffee need?", "Is my synthetic data good enough to trust?", "Give me 5 test cases for chickpea"
].forEach(t => $("#suggest").append(el("button", {type: "button", text: t, onclick: () => sendChat(t)})));

/* ---------- test bench ---------- */
$("#btn-suite").addEventListener("click", async e => {
  const b = e.currentTarget, out = $("#suite"); b.disabled = true; out.textContent = "Running…";
  try { renderSuite(await api("/api/v1/testing/report"), out); } catch (err) { out.textContent = err.message; }
  finally { b.disabled = false; }
});
function renderSuite(r, out) {
  out.replaceChildren();
  const failed = r.checks.filter(c => !c.passed).length;
  out.append(el("div", {class: "verdict " + (r.passed ? "pass" : "fail"), text: r.passed ? "All checks passed" : `${failed} check${failed > 1 ? "s" : ""} failed`}));
  out.append(el("table", {}, el("thead", {}, el("tr", {}, ["Check", "Value", "Limit", "Result"].map(h => el("th", {text: h})))),
    el("tbody", {}, r.checks.map(c => el("tr", {}, el("td", {}, c.name, el("div", {class: "hint", text: c.note})),
      el("td", {class: "num", text: c.value}), el("td", {class: "num", text: c.threshold}),
      el("td", {}, el("span", {class: "tag " + (c.passed ? "pass" : "fail"), text: c.passed ? "✓ pass" : "✗ fail"})))))));
  const fid = r.fidelity.features;
  const left = el("div", {}, el("h3", {text: "Real vs synthetic, per feature"}),
    el("p", {class: "hint", text: "Kolmogorov–Smirnov distance: 0 means identical distributions."}),
    el("table", {}, el("tbody", {}, Object.entries(fid).map(([f, v]) => el("tr", {}, el("td", {text: LABEL[f]}),
      el("td", {}, el("span", {class: "kbar"}, el("i", {style: `width:${Math.min(100, v.ks_statistic / 0.2 * 100)}%`})), v.ks_statistic.toFixed(3)),
      el("td", {class: "hint", text: `mean ${v.real_mean} → ${v.synth_mean}`}))))));
  const u = r.utility, rb = r.robustness;
  const right = el("div", {}, el("h3", {text: "Accuracy on real held-out data"}),
    el("p", {class: "hint", text: u.evaluated_on}),
    el("table", {}, el("thead", {}, el("tr", {}, ["Trained on", "Accuracy", "F1"].map(h => el("th", {text: h})))),
      el("tbody", {}, ["real", "synthetic", "hybrid"].map(k => el("tr", {}, el("td", {text: MODEL_LABEL[k]}),
        el("td", {class: "num", text: pct(u[k].accuracy, 2)}), el("td", {class: "num", text: u[k].f1.toFixed(4)}))))),
    el("h3", {text: "Robustness"}),
    el("p", {class: "hint", text: `Noise: ${rb.noise_level}. Share of predictions that did not change:`}),
    el("table", {}, el("tbody", {}, Object.entries(rb.prediction_stability).map(([k, v]) => el("tr", {}, el("td", {text: MODEL_LABEL[k]}), el("td", {class: "num", text: pct(v, 1)}))))));
  out.append(el("div", {class: "cols"}, left, right));
}
$("#sc-form").addEventListener("submit", async e => {
  e.preventDefault(); const out = $("#sc-out"), b = e.submitter || e.target.querySelector("button[type=submit]"); b.disabled = true; out.textContent = "Generating…";
  try {
    const r = await api("/api/v1/testing/scenarios", {crop: $("#sc-crop").value, n: parseInt($("#sc-n").value, 10)});
    out.replaceChildren(el("p", {class: "hint", text: `Generated by ${r.generated_by}` + (r.dropped_invalid ? ` · ${r.dropped_invalid} invalid case(s) discarded` : "") +
      ` · agreement ${pct(r.summary.model_agreement_rate)} · matched expected crop ${pct(r.summary.expected_match_rate)}`}),
      el("table", {}, el("thead", {}, el("tr", {}, ["Scenario", "Kind", "Real", "Synthetic", "Hybrid", "Expected"].map(h => el("th", {text: h})))),
        el("tbody", {}, r.results.map(x => el("tr", {}, el("td", {text: x.scenario.description}), el("td", {text: x.scenario.kind}),
          ["real", "synthetic", "hybrid"].map(k => el("td", {text: x.predictions[k]})),
          el("td", {}, x.matches_expected === null ? "n/a" : el("span", {class: "tag " + (x.matches_expected ? "pass" : "fail"), text: (x.matches_expected ? "✓ " : "✗ ") + x.scenario.expected_crop}))))))
    );
  } catch (err) { out.textContent = err.message; } finally { b.disabled = false; }
});

/* ---------- boot ---------- */
(async function init() {
  try {
    const [m, s] = await Promise.all([api("/api/v1/crops"), api("/api/v1/ai/status")]);
    meta = m; $("#backend").textContent = "AI: " + s.backend;
    buildGauges();
    for (const sel of [$("#preset"), $("#sc-crop")]) meta.crops.forEach(c => sel.append(el("option", {value: c, text: c})));
    const apply = c => { const v = {}; FEATS.forEach(f => v[f] = meta.profiles[c].features[f].mean); v.N = Math.round(v.N); v.P = Math.round(v.P); v.K = Math.round(v.K); setValues(v); };
    $("#preset").addEventListener("change", e => { apply(e.target.value); setBandCrop(e.target.value); });
    $("#preset").value = "rice"; apply("rice");
    if (s.backend.startsWith("rule-based")) $("#chat-lede").textContent += " No LLM key is configured, so it runs in offline mode: it can read explicit numbers and run the models, but not hold a free conversation.";
  } catch (err) { $("#error").textContent = "Could not reach the API: " + err.message; $("#error").hidden = false; }
})();
