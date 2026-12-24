"use strict";
const $ = (s) => document.querySelector(s);
const state = { images: [], results: null, selected: null, tab: "adjust", busy: false };

/* ---------- helpers ---------- */
function esc(t) { const d = document.createElement("div"); d.textContent = t ?? ""; return d.innerHTML; }
function toast(msg, isError) {
  const t = $("#toast"); t.textContent = msg; t.className = "toast" + (isError ? " error" : ""); t.hidden = false;
  clearTimeout(toast.t); toast.t = setTimeout(() => (t.hidden = true), isError ? 6000 : 2600);
}
async function api(path, opts = {}) {
  let res;
  try { res = await fetch("/api" + path, opts); }
  catch { throw new Error("Cannot reach the server. Is it still running?"); }
  if (res.status === 204) return null;
  const body = await res.json().catch(() => ({}));
  if (!res.ok) {
    const e = body.error || {};
    const hint = e.details && e.details.try ? " Try: " + e.details.try.slice(0, 3).join(", ") + "." : "";
    throw new Error((e.message || "Request failed (" + res.status + ").") + hint);
  }
  return body;
}
const post = (p, data) => api(p, { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(data) });

/* ---------- library + search ---------- */
async function loadLibrary() {
  state.images = (await api("/images")).images;
  if (state.selected) state.selected = state.images.find((i) => i.id === state.selected.id) || null;
  render();
}
async function runSearch(q) {
  q = q.trim();
  if (!q) return clearSearch();
  try {
    const r = await api("/search?q=" + encodeURIComponent(q) + "&k=24");
    state.results = r;
    render();
  } catch (e) { toast(e.message, true); }
}
function clearSearch() { state.results = null; $("#q").value = ""; render(); }

function render() {
  const list = state.results ? state.results.results : state.images;
  const grid = $("#grid"); grid.innerHTML = "";
  list.forEach((img) => {
    const b = document.createElement("button");
    b.className = "card"; b.type = "button";
    b.setAttribute("aria-pressed", state.selected && state.selected.id === img.id);
    const score = img.score != null
      ? `<div class="score"><i><b style="width:${Math.round(img.score * 100)}%"></b></i>${Math.round(img.score * 100)}% match</div>` : "";
    b.innerHTML = `<img loading="lazy" alt="${esc(img.name)}" src="${img.thumb_url}">
      <div class="meta"><div class="name">${esc(img.name)}</div>
      <div class="cap">${esc(img.user_caption || img.caption)}</div>${score}</div>`;
    b.onclick = () => { state.selected = img; state.tab = "adjust"; render(); };
    grid.appendChild(b);
  });
  const empty = $("#empty");
  empty.hidden = list.length > 0;
  if (!list.length) empty.textContent = state.results
    ? `Nothing matches "${state.results.query}" yet. Try a simpler word like sunset, mountain, ocean, forest or night, or add a caption to your images.`
    : "Your library is empty. Upload images or drop them anywhere on this page.";
  $("#status").textContent = state.results
    ? `${state.results.count} result${state.results.count === 1 ? "" : "s"} for "${state.results.query}"`
    : `${state.images.length} image${state.images.length === 1 ? "" : "s"}`;
  $("#clearSearch").hidden = !state.results;
  renderEditor();
}

/* ---------- upload ---------- */
async function upload(files) {
  if (!files.length) return;
  const fd = new FormData(); [...files].forEach((f) => fd.append("file", f));
  try {
    const r = await api("/images", { method: "POST", body: fd });
    toast(`Uploaded ${r.uploaded.length} image${r.uploaded.length === 1 ? "" : "s"}` + (r.failed.length ? `, ${r.failed.length} skipped: ${r.failed[0].error}` : ""), r.failed.length > 0);
    await loadLibrary();
    state.selected = state.images.find((i) => i.id === r.uploaded[0].id); render();
  } catch (e) { toast(e.message, true); }
}

/* ---------- editor ---------- */
function renderEditor() {
  const ed = $("#editor"); const img = state.selected;
  if (!img) { ed.innerHTML = `<p class="placeholder">Select an image to edit it. Every change is saved as a new version, so you can always go back.</p>`; return; }
  ed.innerHTML = `
    <div class="head"><span class="title" title="${esc(img.name)}">${esc(img.name)}</span><span class="muted">v${img.current_version}, ${img.width}x${img.height}</span></div>
    <div class="stage"><img id="preview" alt="${esc(img.name)}" src="${img.url}"></div>
    <div class="tabs" role="tablist">
      ${[["adjust", "Adjust"], ["describe", "Describe"], ["versions", "Versions"], ["caption", "Caption"]]
        .map(([k, l]) => `<button role="tab" data-tab="${k}" aria-selected="${state.tab === k}">${l}</button>`).join("")}
    </div>
    <div id="pane"></div>`;
  ed.querySelectorAll("[data-tab]").forEach((b) => (b.onclick = () => { state.tab = b.dataset.tab; renderEditor(); }));
  ({ adjust: paneAdjust, describe: paneDescribe, versions: paneVersions, caption: paneCaption })[state.tab](img);
}

async function applyEdit(ops) {
  if (state.busy) return; state.busy = true;
  try {
    const img = await post(`/images/${state.selected.id}/edit`, { operations: ops });
    await loadLibrary(); state.selected = state.images.find((i) => i.id === img.id); render();
    toast("Saved as version " + img.current_version);
  } catch (e) { toast(e.message, true); } finally { state.busy = false; }
}

function paneAdjust() {
  const sliders = [["brightness", "Brightness"], ["contrast", "Contrast"], ["saturation", "Saturation"], ["sharpness", "Sharpness"]];
  $("#pane").innerHTML = `
    ${sliders.map(([k, l]) => `<div class="row"><label for="s_${k}">${l}</label><input id="s_${k}" data-k="${k}" type="range" min="0.2" max="2" step="0.05" value="1"><output>1.0</output></div>`).join("")}
    <p class="hint">Brightness, contrast and saturation preview live; the saved result is rendered by the server.</p>
    <div class="btns"><button class="btn primary" id="applySl">Apply adjustments</button></div>
    <h3>One-click looks</h3>
    <div class="btns">
      ${[["auto_contrast", "Auto enhance"], ["grayscale", "Black and white"], ["sepia", "Sepia"], ["warm", "Warmer"], ["cool", "Cooler"],
         ["vignette", "Vignette"], ["blur", "Blur"], ["sharpen", "Sharpen"], ["invert", "Invert"]]
        .map(([k, l]) => `<button class="btn" data-op="${k}">${l}</button>`).join("")}
    </div>
    <h3>Transform</h3>
    <div class="btns">
      <button class="btn" data-op="rotate" data-p='{"degrees":-90}'>Rotate left</button>
      <button class="btn" data-op="rotate" data-p='{"degrees":90}'>Rotate right</button>
      <button class="btn" data-op="flip_h">Flip horizontal</button>
      <button class="btn" data-op="flip_v">Flip vertical</button>
      <button class="btn" data-op="crop_ratio" data-p='{"ratio":"1:1"}'>Crop square</button>
      <button class="btn" data-op="crop_ratio" data-p='{"ratio":"16:9"}'>Crop 16:9</button>
      <button class="btn" data-op="resize" data-p='{"scale":0.5}'>Half size</button>
    </div>
    <div class="btns"><a class="btn" href="${state.selected.url}&download=1">Download PNG</a>
      <button class="btn danger" id="del">Delete image</button></div>`;
  const prev = $("#preview");
  const live = () => {
    const v = (k) => $(`#s_${k}`).value;
    prev.style.filter = `brightness(${v("brightness")}) contrast(${v("contrast")}) saturate(${v("saturation")})`;
  };
  document.querySelectorAll("input[data-k]").forEach((s) => (s.oninput = () => { s.nextElementSibling.value = (+s.value).toFixed(2).replace(/0$/, ""); live(); }));
  $("#applySl").onclick = () => {
    const ops = [...document.querySelectorAll("input[data-k]")].filter((s) => +s.value !== 1).map((s) => ({ op: s.dataset.k, params: { factor: +s.value } }));
    ops.length ? applyEdit(ops) : toast("Move a slider first.");
  };
  document.querySelectorAll("[data-op]").forEach((b) => (b.onclick = () => applyEdit([{ op: b.dataset.op, params: b.dataset.p ? JSON.parse(b.dataset.p) : {} }])));
  $("#del").onclick = async () => {
    if (!confirm(`Delete "${state.selected.name}" and all its versions? This cannot be undone.`)) return;
    try { await api(`/images/${state.selected.id}`, { method: "DELETE" }); state.selected = null; state.results = null; await loadLibrary(); toast("Image deleted"); }
    catch (e) { toast(e.message, true); }
  };
}

function paneDescribe() {
  $("#pane").innerHTML = `
    <label for="nl" class="muted">Tell the editor what to do in plain English</label>
    <input id="nl" class="nl" placeholder="make it warmer and a bit sharper" maxlength="300">
    <div class="btns"><button class="btn primary" id="runNl">Apply</button></div>
    <p class="hint">Examples: "brighter and more contrast", "vintage look", "black and white", "dramatic", "rotate left", "square crop".</p>
    <p id="nlOut" class="hint"></p>`;
  const go = async () => {
    try {
      const r = await post(`/images/${state.selected.id}/edit-text`, { instruction: $("#nl").value });
      await loadLibrary(); state.selected = state.images.find((i) => i.id === r.image.id); state.tab = "describe"; render();
      $("#nlOut").textContent = "Applied: " + r.interpreted.operations.map((o) => o.op).join(", ");
    } catch (e) { toast(e.message, true); }
  };
  $("#runNl").onclick = go; $("#nl").onkeydown = (e) => e.key === "Enter" && go();
}

function paneVersions(img) {
  $("#pane").innerHTML = img.versions.map((v) => `
    <div class="ver ${v.current ? "current" : ""}">
      <img alt="Version ${v.version}" src="${v.thumb_url}">
      <div class="what"><b>v${v.version}</b> ${esc(v.op)}<div class="muted">${new Date(v.created_at).toLocaleString()}</div></div>
      ${v.current ? "" : `<button class="btn" data-restore="${v.version}">Restore</button>`}
    </div>`).join("");
  document.querySelectorAll("[data-restore]").forEach((b) => (b.onclick = async () => {
    try { const r = await post(`/images/${img.id}/restore`, { version: +b.dataset.restore });
      await loadLibrary(); state.selected = state.images.find((i) => i.id === r.id); render(); toast("Restored as version " + r.current_version);
    } catch (e) { toast(e.message, true); }
  }));
}

function paneCaption(img) {
  $("#pane").innerHTML = `
    <h3>Automatic caption</h3><div class="auto">${esc(img.caption)}</div>
    <label for="cap"><h3>Your caption (searchable)</h3></label>
    <textarea id="cap" maxlength="500" placeholder="e.g. Golden hour at the lake, July trip">${esc(img.user_caption)}</textarea>
    <div class="btns"><button class="btn primary" id="saveCap">Save caption</button></div>
    <p class="hint">Search looks at your caption, the file name and the automatic caption, and re-indexes whenever either changes.</p>`;
  $("#saveCap").onclick = async () => {
    try { const r = await api(`/images/${img.id}`, { method: "PATCH", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ caption: $("#cap").value }) });
      await loadLibrary(); state.selected = state.images.find((i) => i.id === r.id); state.tab = "caption"; render(); toast("Caption saved and re-indexed");
    } catch (e) { toast(e.message, true); }
  };
}

/* ---------- wiring ---------- */
$("#searchForm").onsubmit = (e) => { e.preventDefault(); runSearch($("#q").value); };
$("#clearSearch").onclick = clearSearch;
$("#fileInput").onchange = (e) => { upload(e.target.files); e.target.value = ""; };
let dragDepth = 0;
addEventListener("dragenter", (e) => { e.preventDefault(); dragDepth++; $("#drop").hidden = false; });
addEventListener("dragleave", () => { if (--dragDepth <= 0) { dragDepth = 0; $("#drop").hidden = true; } });
addEventListener("dragover", (e) => e.preventDefault());
addEventListener("drop", (e) => { e.preventDefault(); dragDepth = 0; $("#drop").hidden = true; upload(e.dataTransfer.files); });
loadLibrary().catch((e) => toast(e.message, true));
