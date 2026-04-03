// app.js (20260122-2) — FULL REVISED
const $ = (id) => document.getElementById(id);

// ---------------------------
// Error hold (client-side)
// ---------------------------
const ERR_HOLD_MS = 10_000;

let _errStickyMsg = "";
let _errStickyUntil = 0;

function _nowMs() { return Date.now(); }

function _setStickyError(msg) {
  const m = String(msg || "").trim();
  if (!m) return;
  _errStickyMsg = m;
  _errStickyUntil = _nowMs() + ERR_HOLD_MS;
}

function showErr(msg) {
  const box = $("errBox");
  const txt = $("errText");
  if (!box || !txt) return;

  const m = String(msg || "").trim();
  if (!m) {
    box.classList.add("hidden");
    txt.textContent = "";
    return;
  }

  box.classList.remove("hidden");
  txt.textContent = m;
}

function _renderErrorFromSources(statusErr, localErr) {
  if (statusErr && String(statusErr).trim()) _setStickyError(statusErr);
  if (localErr && String(localErr).trim()) _setStickyError(localErr);

  if (_errStickyMsg && _nowMs() < _errStickyUntil) {
    showErr(_errStickyMsg);
    return;
  }

  _errStickyMsg = "";
  _errStickyUntil = 0;
  showErr("");
}

// ---------------------------
// Online pill
// ---------------------------
function setOnline(on) {
  const el = $("pillOnline");
  if (!el) return;
  el.textContent = on ? "ONLINE" : "OFFLINE";
  el.classList.toggle("ok", !!on);
}

// ---------------------------
// Mode: Text / Voice (client UI only)
// ---------------------------
function setMode(mode) {
  const pill = $("pillMode");
  const pText = $("panelText");
  const pVoice = $("panelVoice");
  const btnText = $("modeText");
  const btnVoice = $("modeVoice");

  if (pill) pill.textContent = `mode: ${mode}`;

  const isVoice = (mode === "voice");
  if (pText) pText.classList.toggle("hidden", isVoice);
  if (pVoice) pVoice.classList.toggle("hidden", !isVoice);

  if (btnText) btnText.classList.toggle("active", !isVoice);
  if (btnVoice) btnVoice.classList.toggle("active", isVoice);
}

// ---------------------------
// Builder helpers
// ---------------------------
function slotSelected() {
  const v = ($("bSlot")?.value ?? "").trim();
  return v !== "";
}

function buildSentence() {
  const color = ($("bColor")?.value ?? "노란").trim();
  const slot = ($("bSlot")?.value ?? "3").trim();
  return `${color} ${slot}번`.trim();
}

function updateBuilderPreview() {
  const pre = $("bPreview");
  if (pre) pre.textContent = buildSentence();
}

function fillTextFromBuilder() {
  const use = $("bUse")?.checked ?? true;
  if (!use) return;
  const cmd = $("cmd");
  if (cmd) cmd.value = buildSentence();
}

// ---------------------------
// Slot state cache (from /api/status)
// ---------------------------
let _slotOccupied = {}; // {"1":true,...}

function _isSlotOccupied(slot) {
  const k = String(slot);
  return !!(_slotOccupied && (_slotOccupied[k] || _slotOccupied[slot]));
}

// ---------------------------
// Slot state UI
// ---------------------------
function renderSlotState(j) {
  if ($("pickCounter") && j?.pick_counter !== undefined) {
    $("pickCounter").textContent = `picks: ${j.pick_counter}`;
  }

  if ($("slotStatus") && j?.slot_occupied) {
    const used = Object.entries(j.slot_occupied)
      .filter(([_, v]) => !!v)
      .map(([k, _]) => k);
    $("slotStatus").textContent = used.length ? `occupied: ${used.join(", ")}` : `occupied: (none)`;
  }

  const sel = $("bSlot");
  if (sel && j?.slot_occupied) {
    for (const opt of sel.querySelectorAll("option")) {
      const v = (opt.value || "").trim();
      if (!v) continue;
      const occ = !!j.slot_occupied[v];
      opt.disabled = occ;
      opt.textContent = occ ? `${v}번 (occupied)` : `${v}번`;
    }
  }
}

// ---------------------------
// Formatting helpers
// ---------------------------
function _fmtNum(x, n=3) {
  if (x === null || x === undefined) return "-";
  const v = Number(x);
  if (!Number.isFinite(v)) return String(x);
  return v.toFixed(n);
}
function _fmtVec3Str(s) {
  // accept string already formatted on server OR array
  if (typeof s === "string" && s.trim()) return s.trim();
  if (!Array.isArray(s) || s.length < 3) return "-";
  return `(${_fmtNum(s[0])}, ${_fmtNum(s[1])}, ${_fmtNum(s[2])})`;
}
function _fmtRPYStr(s) {
  if (typeof s === "string" && s.trim()) return s.trim();
  if (!Array.isArray(s) || s.length < 3) return "-";
  return `(${_fmtNum(s[0],1)}°, ${_fmtNum(s[1],1)}°, ${_fmtNum(s[2],1)}°)`;
}
function _safeJson(x) {
  try {
    if (typeof x === "string") return x;
    return JSON.stringify(x);
  } catch {
    return String(x);
  }
}

// ---------------------------
// Commands
// ---------------------------
async function sendQuickWith(color, slot) {
  let localErr = "";
  try {
    if (!Number.isFinite(slot) || slot < 1 || slot > 9) {
      localErr = "invalid slot";
      _renderErrorFromSources("", localErr);
      return;
    }

    // extra client safety
    if (_isSlotOccupied(slot)) {
      _renderErrorFromSources(
        "",
        `슬롯 ${slot}은 이미 사용 중입니다. 다른 슬롯을 선택해 주세요.\nSlot ${slot} is already occupied.`
      );
      return;
    }

    const r = await fetch("/api/quick", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ color, slot }),
    });

    const j = await r.json().catch(() => ({}));

    if (!r.ok || j?.ok === false) {
      localErr = j?.reason || `quick failed: ${r.status}`;
      _renderErrorFromSources("", localErr);
      return;
    }

    if ($("cmd") && j?.sent_command) $("cmd").value = j.sent_command;

    await tick();
  } catch (e) {
    localErr = String(e);
    _renderErrorFromSources("", localErr);
  }
}

async function sendQuick() {
  let localErr = "";
  try {
    const colorKo = ($("bColor")?.value ?? "노란").trim();
    const map = { "빨간": "red", "초록": "green", "파란": "blue", "노란": "yellow", "검은": "black" };
    const color = map[colorKo] || "yellow";

    const slotStr = ($("bSlot")?.value ?? "").trim();
    const slot = parseInt(slotStr, 10);
    if (!Number.isFinite(slot)) {
      localErr = "invalid slot";
      _renderErrorFromSources("", localErr);
      return;
    }

    return await sendQuickWith(color, slot);
  } catch (e) {
    localErr = String(e);
    _renderErrorFromSources("", localErr);
  }
}

async function sendCmd(allowQuick = true) {
  let localErr = "";
  try {
    const useBuilder = $("bUse")?.checked ?? false;
    let text = ($("cmd")?.value ?? "").trim();

    if (useBuilder) {
      if (allowQuick && slotSelected()) return await sendQuick();
      text = buildSentence();
      if ($("cmd")) $("cmd").value = text;
    }

    if (!text) return;

    const r = await fetch("/api/command", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ text }),
    });

    let j = {};
    try { j = await r.json(); } catch (_) {}

    if (!r.ok || j?.ok === false) {
      localErr = j?.reason || `command failed: ${r.status}`;
      _renderErrorFromSources("", localErr);
      return;
    }
  } catch (e) {
    localErr = String(e);
    _renderErrorFromSources("", localErr);
  }
}

// ---------------------------
// Voice parsing -> {color, slot} for /api/quick
// ---------------------------
function _normalizeText(s) {
  return String(s || "")
    .toLowerCase()
    .replace(/\s+/g, " ")
    .trim();
}

function _parseColorSlot(textRaw) {
  const s = _normalizeText(textRaw);

  let color = null;
  if (s.includes("빨강") || s.includes("빨간") || s.includes("레드") || s.includes("red")) color = "red";
  else if (s.includes("파랑") || s.includes("파란") || s.includes("블루") || s.includes("blue")) color = "blue";
  else if (s.includes("초록") || s.includes("그린") || s.includes("green")) color = "green";
  else if (s.includes("노랑") || s.includes("노란") || s.includes("옐로") || s.includes("yellow")) color = "yellow";
  else if (s.includes("검정") || s.includes("검은") || s.includes("블랙") || s.includes("black")) color = "black";

  let slot = null;

  let m = s.match(/(?:슬롯|slot)\s*([1-9])/);
  if (m) slot = parseInt(m[1], 10);

  if (slot == null) {
    m = s.match(/([1-9])\s*(?:번|칸)/);
    if (m) slot = parseInt(m[1], 10);
  }

  if (slot == null) {
    m = s.match(/(?:^|[^\d])([1-9])(?:[^\d]|$)/);
    if (m) slot = parseInt(m[1], 10);
  }

  if (!color || !Number.isFinite(slot)) return null;
  return { color, slot };
}

// ---------------------------
// Voice auto-send
// ---------------------------
const VOICE_AUTO_SEND_ENABLED = true;
const VOICE_AUTO_SEND_SILENCE_MS = 2000;

let _voiceAutoTimer = null;
let _lastAutoSentVoiceText = "";

function _cancelVoiceAutoSend() {
  if (_voiceAutoTimer) {
    clearTimeout(_voiceAutoTimer);
    _voiceAutoTimer = null;
  }
}

function _scheduleVoiceAutoSend(latestText) {
  if (!VOICE_AUTO_SEND_ENABLED) return;

  const t = String(latestText || "").trim();
  if (!t) {
    _cancelVoiceAutoSend();
    return;
  }

  _cancelVoiceAutoSend();

  _voiceAutoTimer = setTimeout(async () => {
    const cur = String(($("voiceText")?.value ?? "")).trim();
    if (!cur) return;
    if (cur === _lastAutoSentVoiceText) return;

    if ($("cmd")) $("cmd").value = cur;

    const parsed = _parseColorSlot(cur);

    const bUse = $("bUse");
    const prevUse = bUse ? !!bUse.checked : false;
    if (bUse) bUse.checked = false;

    try {
      if (parsed) {
        if (_isSlotOccupied(parsed.slot)) {
          _renderErrorFromSources(
            "",
            `슬롯 ${parsed.slot}은 이미 사용 중입니다. 다른 슬롯을 선택해 주세요.\nSlot ${parsed.slot} is already occupied.`
          );
          return;
        }
        await sendQuickWith(parsed.color, parsed.slot);
        _lastAutoSentVoiceText = cur;
      } else {
        _renderErrorFromSources(
          "",
          `음성 명령을 이해하지 못했습니다. "빨간 2번"처럼 말해 주세요.\nVoice command unclear. Say like "red slot 2".`
        );
      }
    } catch (e) {
      _renderErrorFromSources(
        "",
        `오류가 발생했습니다. 다시 시도해 주세요.\nAn error occurred. Please try again.`
      );
    } finally {
      if (bUse) bUse.checked = prevUse;
    }
  }, VOICE_AUTO_SEND_SILENCE_MS);
}

// ---------------------------
// Voice (Web Speech API)
// ---------------------------
let rec = null;
let recRunning = false;

function supportsSpeech() {
  return !!(window.SpeechRecognition || window.webkitSpeechRecognition);
}

function initSpeech() {
  const SR = window.SpeechRecognition || window.webkitSpeechRecognition;
  if (!SR) return null;

  const r = new SR();
  r.lang = "ko-KR";
  r.interimResults = true;
  r.continuous = true;
  return r;
}

function setMicUI(state, msg) {
  const st = $("micStatus");
  const b0 = $("btnMic");
  const b1 = $("btnMicStop");
  if (st) st.textContent = `mic: ${msg || state}`;
  if (b0) b0.disabled = (state === "running");
  if (b1) b1.disabled = (state !== "running");
}

function voiceStart() {
  if (!supportsSpeech()) {
    _renderErrorFromSources("", "Voice is not supported in this browser. Try Chrome/Edge.");
    return;
  }
  if (!rec) rec = initSpeech();
  if (!rec) return;

  _cancelVoiceAutoSend();

  const out = $("voiceText");
  if (out) out.value = "";

  _lastAutoSentVoiceText = "";

  rec.onresult = (ev) => {
    let finalText = "";
    let interim = "";
    for (let i = ev.resultIndex; i < ev.results.length; i++) {
      const txt = ev.results[i][0].transcript;
      if (ev.results[i].isFinal) finalText += txt;
      else interim += txt;
    }
    const merged = (finalText + (interim ? (" " + interim) : "")).trim();
    if (out) out.value = merged;
    _scheduleVoiceAutoSend(merged);
  };

  rec.onerror = (e) => {
    recRunning = false;
    setMicUI("idle", "error");
    _cancelVoiceAutoSend();
    _renderErrorFromSources("", `Voice error: ${e?.error || "unknown"}`);
  };

  rec.onend = () => {
    if (recRunning) {
      recRunning = false;
      setMicUI("idle", "stopped");
    }
    _cancelVoiceAutoSend();
  };

  try {
    rec.start();
    recRunning = true;
    setMicUI("running", "listening");
  } catch (e) {
    _renderErrorFromSources("", `Voice start failed: ${String(e)}`);
  }
}

function voiceStop() {
  _cancelVoiceAutoSend();
  if (rec && recRunning) {
    recRunning = false;
    try { rec.stop(); } catch {}
    setMicUI("idle", "stopped");
  }
}

// ---------------------------
// Images
// ---------------------------
async function updateImageSource(imgId, phId, apiUrl) {
  const img = $(imgId);
  const ph = $(phId);
  if (!img) return;

  try {
    const response = await fetch(`${apiUrl}?t=${Date.now()}`, { cache: "no-store" });
    if (!response.ok) throw new Error(`HTTP Error: ${response.status}`);

    const blob = await response.blob();
    if (blob && blob.size > 10) {
      const newUrl = URL.createObjectURL(blob);
      const oldUrl = img.src;

      img.src = newUrl;
      img.style.display = "block";
      if (ph) ph.style.display = "none";

      if (oldUrl && oldUrl.startsWith("blob:")) URL.revokeObjectURL(oldUrl);
    } else {
      if (ph) ph.style.display = "flex";
      img.src = "";
    }
  } catch (_) {
    if (ph) ph.style.display = "flex";
    img.src = "";
  }
}

// ---------------------------
// Joint visualization (canvas + list)
// ---------------------------
const JOINT_MAX_POINTS = 240;        // per joint
const JOINT_POLL_DT_MS = 300;        // loop delay
const JOINT_DT_SEC = JOINT_POLL_DT_MS / 1000.0;

let _jointEnabled = {};              // name -> bool
let _jointHistory = {};              // name -> {t:[], v:[]}
let _jointT = 0.0;

function _ensureJoint(name) {
  if (!_jointHistory[name]) _jointHistory[name] = { t: [], v: [] };
  if (_jointEnabled[name] === undefined) _jointEnabled[name] = true;
}

function _pushJointSample(name, v) {
  _ensureJoint(name);
  const h = _jointHistory[name];
  h.t.push(_jointT);
  h.v.push(v);
  if (h.t.length > JOINT_MAX_POINTS) {
    h.t.shift();
    h.v.shift();
  }
}

function _clearJointHistory() {
  _jointHistory = {};
  _jointT = 0.0;
}

function _renderJointList(names, pos) {
  const box = $("jointList");
  if (!box) return;

  const rows = [];
  for (let i = 0; i < names.length; i++) {
    const n = names[i];
    const v = (pos && pos.length > i) ? pos[i] : null;
    _ensureJoint(n);

    const checked = !!_jointEnabled[n];
    rows.push(`
      <div class="jRow">
        <label class="jChk">
          <input type="checkbox" data-j="${n}" ${checked ? "checked" : ""} />
          <span class="jName mono">${n}</span>
        </label>
        <div class="jVal mono">${_fmtNum(v, 3)}</div>
      </div>
    `);
  }

  box.innerHTML = `
    <div class="jHeader">
      <div class="jTitle mono">joints</div>
      <div class="jBtns">
        <button id="btnJClear" class="btn mini" type="button">Clear</button>
      </div>
    </div>
    <div class="jRows">${rows.join("")}</div>
  `;

  for (const inp of box.querySelectorAll("input[type='checkbox'][data-j]")) {
    inp.addEventListener("change", (e) => {
      const name = e.target.getAttribute("data-j");
      _jointEnabled[name] = !!e.target.checked;
      _drawJointCanvas();
    });
  }

  box.querySelector("#btnJClear")?.addEventListener("click", () => {
    _clearJointHistory();
    _drawJointCanvas();
  });
}

function _drawJointCanvas() {
  const cv = $("jointCanvas");
  if (!cv) return;
  const ctx = cv.getContext("2d");
  if (!ctx) return;

  const rect = cv.getBoundingClientRect();
  const dpr = window.devicePixelRatio || 1;
  const W = Math.max(10, Math.floor(rect.width));
  const H = Math.max(10, Math.floor(rect.height));
  cv.width = Math.floor(W * dpr);
  cv.height = Math.floor(H * dpr);
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);

  ctx.clearRect(0, 0, W, H);
  ctx.fillStyle = "rgba(0,0,0,0.14)";
  ctx.fillRect(0, 0, W, H);

  const series = Object.keys(_jointHistory).filter((n) => _jointEnabled[n]);
  if (!series.length) {
    ctx.fillStyle = "rgba(233,236,255,0.55)";
    ctx.font = "12px ui-monospace, Menlo, Consolas, monospace";
    ctx.fillText("no joints selected", 10, 18);
    return;
  }

  let tMin = Infinity, tMax = -Infinity;
  let vMin = Infinity, vMax = -Infinity;

  for (const n of series) {
    const h = _jointHistory[n];
    if (!h || !h.t.length) continue;
    tMin = Math.min(tMin, h.t[0]);
    tMax = Math.max(tMax, h.t[h.t.length - 1]);
    for (const v of h.v) {
      if (!Number.isFinite(v)) continue;
      vMin = Math.min(vMin, v);
      vMax = Math.max(vMax, v);
    }
  }

  if (!Number.isFinite(tMin) || !Number.isFinite(vMin) || tMax <= tMin) {
    ctx.fillStyle = "rgba(233,236,255,0.55)";
    ctx.font = "12px ui-monospace, Menlo, Consolas, monospace";
    ctx.fillText("waiting samples...", 10, 18);
    return;
  }

  const vPad = (vMax - vMin) * 0.08 + 1e-6;
  vMin -= vPad;
  vMax += vPad;

  const padL = 36, padR = 10, padT = 10, padB = 18;
  const plotW = W - padL - padR;
  const plotH = H - padT - padB;

  ctx.strokeStyle = "rgba(255,255,255,0.06)";
  ctx.lineWidth = 1;
  for (let i = 0; i <= 4; i++) {
    const y = padT + (plotH * i / 4);
    ctx.beginPath();
    ctx.moveTo(padL, y);
    ctx.lineTo(padL + plotW, y);
    ctx.stroke();
  }

  ctx.fillStyle = "rgba(233,236,255,0.55)";
  ctx.font = "11px ui-monospace, Menlo, Consolas, monospace";
  ctx.fillText(_fmtNum(vMax, 2), 8, padT + 10);
  ctx.fillText(_fmtNum((vMin + vMax) / 2, 2), 8, padT + plotH / 2 + 4);
  ctx.fillText(_fmtNum(vMin, 2), 8, padT + plotH + 4);

  for (let si = 0; si < series.length; si++) {
    const n = series[si];
    const h = _jointHistory[n];
    if (!h || h.t.length < 2) continue;

    const hue = Math.floor((si * 360) / Math.max(1, series.length));
    ctx.strokeStyle = `hsla(${hue}, 85%, 60%, 0.95)`;
    ctx.lineWidth = 2;

    ctx.beginPath();
    for (let i = 0; i < h.t.length; i++) {
      const tt = h.t[i];
      const vv = h.v[i];
      const x = padL + ((tt - tMin) / (tMax - tMin)) * plotW;
      const y = padT + (1 - ((vv - vMin) / (vMax - vMin))) * plotH;
      if (i === 0) ctx.moveTo(x, y);
      else ctx.lineTo(x, y);
    }
    ctx.stroke();
  }

  ctx.fillStyle = "rgba(233,236,255,0.55)";
  ctx.font = "11px ui-monospace, Menlo, Consolas, monospace";
  ctx.fillText(`t: ${_fmtNum(tMax, 1)}s`, W - 90, H - 6);
}

function _consumeJointSnapshot(j) {
  const js = j?.joints || null;
  if (!js) return;

  const names = Array.isArray(js.names) ? js.names : [];
  const pos = Array.isArray(js.position) ? js.position : [];

  if (!names.length || !pos.length) return;

  _jointT += JOINT_DT_SEC;

  for (let i = 0; i < names.length; i++) {
    const n = names[i];
    const v = Number(pos[i]);
    if (!Number.isFinite(v)) continue;
    _pushJointSample(n, v);
  }

  _renderJointList(names, pos);
  _drawJointCanvas();
}

// ---------------------------
// Render panels (NEW schema)
// ---------------------------
function renderRichPanels(j) {
  const ex = j?.exec_result || null;

  const status = ex?.status ?? "IDLE";
  const cmd = (ex?.command ?? "").trim();

  if ($("exec_status")) $("exec_status").textContent = status || "-";
  if ($("exec_command")) $("exec_command").textContent = cmd || "-";

  if ($("exec_parsed")) {
    const p = ex?.parsed;
    $("exec_parsed").textContent = p ? _safeJson(p) : "-";
  }

  if ($("exec_duration")) {
    const d = ex?.duration_s;
    $("exec_duration").textContent = Number.isFinite(Number(d)) ? `${_fmtNum(d,2)} s` : "-";
  }

  if ($("exec_detail")) {
    const det = ex?.detail;
    if (Array.isArray(det)) $("exec_detail").textContent = det.join("\n");
    else if (det && String(det).trim()) $("exec_detail").textContent = String(det);
    else {
      const le = String(j?.last_error ?? "").trim();
      $("exec_detail").textContent = le ? le : "";
    }
  }

  const pu = j?.pose_used || null;

  if ($("pose_selected")) $("pose_selected").textContent = pu?.selected ?? "-";
  if ($("pose_source")) $("pose_source").textContent = "FoundationPose";
  if ($("pose_frame")) $("pose_frame").textContent = pu?.frame ?? "-";
  if ($("pose_xyz")) $("pose_xyz").textContent = _fmtVec3Str(pu?.xyz);
  if ($("pose_rpy")) $("pose_rpy").textContent = _fmtRPYStr(pu?.rpy);
  if ($("pose_quality")) $("pose_quality").textContent = pu?.quality ?? "-";
  if ($("motion_joints")) $("motion_joints").textContent = pu?.joints ?? "-";

  const lg = j?.log_status || null;

  // name = rosbag/data name + datetime (provided by backend as run_id for now)
  if ($("log_runid")) $("log_runid").textContent = lg?.run_id ?? "-";

  // samples = picked samples count
  if ($("log_count")) {
    const n = lg?.samples;
    $("log_count").textContent = Number.isFinite(Number(n)) ? String(Number(n)) : (n ?? "0");
  }

  if ($("log_saved")) $("log_saved").textContent = lg?.saved ?? "-";
  if ($("log_export")) $("log_export").textContent = lg?.export ?? "-";


  _consumeJointSnapshot(j);
}

// ---------------------------
// Tick
// ---------------------------
async function tick() {
  let statusErr = "";
  try {
    // IMPORTANT: cache-bust + no-store
    const r = await fetch(`/api/status?ts=${Date.now()}`, { cache: "no-store" });
    const j = await r.json();

    setOnline(j?.ok === true);

    if ($("pillBusy")) $("pillBusy").textContent = `busy: ${String(j?.busy ?? "-")}`;
    if ($("pillQueue")) $("pillQueue").textContent = `q: ${String(j?.queue_size ?? "-")}`;

    statusErr = String(j?.last_error ?? "").trim();

    _slotOccupied = j?.slot_occupied || {};

    renderSlotState(j);
    renderRichPanels(j);
  } catch (_) {
    setOnline(false);
  }

  _renderErrorFromSources(statusErr, "");

  updateImageSource("detImg", "detPlaceholder", "/api/debug/detected_box.jpg");
  updateImageSource("fpPoseImg", "fpPosePlaceholder", "/api/debug/fp_pose");
}

// ---------------------------
// Events
// ---------------------------
window.addEventListener("DOMContentLoaded", () => {
  $("modeText")?.addEventListener("click", () => setMode("text"));
  $("modeVoice")?.addEventListener("click", () => setMode("voice"));

  $("send")?.addEventListener("click", () => sendCmd(true));
  $("cmd")?.addEventListener("keydown", (e) => {
    if ((e.ctrlKey || e.metaKey) && e.key === "Enter") sendCmd(true);
  });

  ["bColor", "bSlot", "bUse"].forEach((id) => {
    const el = $(id);
    if (el) {
      el.addEventListener("input", updateBuilderPreview);
      el.addEventListener("change", updateBuilderPreview);
    }
  });

  $("bFill")?.addEventListener("click", (e) => {
    e.preventDefault();
    fillTextFromBuilder();
    updateBuilderPreview();
  });

  $("btnRestart")?.addEventListener("click", async (e) => {
    e.preventDefault();
    try {
      const r = await fetch("/api/restart", { method: "POST" });
      const j = await r.json().catch(() => ({}));
      if (!r.ok || j?.ok === false) {
        _renderErrorFromSources("", j?.reason || `restart failed: ${r.status}`);
        return;
      }
      await tick();
    } catch (err) {
      _renderErrorFromSources("", String(err));
    }
  });

  $("btnMic")?.addEventListener("click", (e) => { e.preventDefault(); voiceStart(); });
  $("btnMicStop")?.addEventListener("click", (e) => { e.preventDefault(); voiceStop(); });

  for (const id of ["voiceUse", "voiceSend"]) {
    const el = $(id);
    if (el) el.style.display = "none";
  }

  updateBuilderPreview();
  setMode("text");
  setMicUI("idle", "idle");

  // ---- sequential polling loop (no overlapping ticks) ----
  (async function loop() {
    while (true) {
      await tick();
      await new Promise((r) => setTimeout(r, JOINT_POLL_DT_MS));
    }
  })();
});
