const $ = (id) => document.getElementById(id);

function setText(id, v) {
  const el = $(id);
  if (!el) return;
  el.textContent = v ?? "";
}

function setOnline(online) {
  const pill = $("pillOnline");  // pillOnline만 사용
  if (!pill) return;
  pill.textContent = online ? "ONLINE" : "OFFLINE";
  pill.classList.toggle("ok", !!online);
}

function setInputMode(input_mode) {
  const pill = $("pillInputMode");  //
  if (!pill) return;
  pill.textContent = input_mode? input_mode.toUpperCase() : "-";
  pill.classList.toggle("ok", !!input_mode);
}

function setModePill(mode) {
  const pill = $("pillMode"); // id는 그대로 써도 됨
  if (!pill) return;
  pill.textContent = mode ? mode.toUpperCase() : "NOT";
  pill.classList.toggle("ok", !!mode);
}


function setBusy(busy) {
  const pill = $("pillBusy");
  if (!pill) return;
  pill.textContent = busy ? "BUSY" : "NOT-BUSY";
  pill.classList.toggle("ok", !busy);
}


function fmtTime(ts) {
  if (!ts) return "-";
  try { return new Date(ts * 1000).toLocaleString(); } catch { return "-"; }
}

async function apiGet(url) {
  const r = await fetch(url, { cache: "no-store" });
  return await r.json();
}
async function apiPost(url, body, isForm=false) {
  const opt = { method: "POST" };
  if (isForm) opt.body = body;
  else {
    opt.headers = { "Content-Type": "application/json" };
    opt.body = JSON.stringify(body);
  }
  const r = await fetch(url, opt);
  return await r.json();
}


function showErr(msg) {
  const box = $("errBox");
  if (!msg) { box.classList.add("hidden"); return; }
  box.classList.remove("hidden");
  setText("errText", msg);
}

function composeFromBuilder() {
  const use = $("bUse").checked;
  if (!use) return null;

  const color = ($("bColor").value || "").trim();
  const dir = ($("bDir").value || "").trim();
  const dist = ($("bDist").value || "").trim();
  const unit = ($("bUnit").value || "cm").trim();

  // 최소한 값이 있어야 빌더 사용
  if (!color || !dir || !dist) return null;

  // 자연어: 파싱기(LLM)와 simple parser가 잘 먹도록 구성
  return `${color} 블럭을 ${dir} ${dist}${unit} 옮겨줘`;
}

function updateBuilderPreview() {
  const cmd = composeFromBuilder();
  setText("bPreview", cmd ? cmd : "(빌더 값 사용 안 함)");
}

async function applyMode() {
  const mode = ($("mode").value || "").trim();
  const r = await apiPost("/api/mode", { mode });
  if (!r.ok) alert(r.reason || "mode set failed");
}

async function sendCmd() {
  //  빌더 우선
  const b = composeFromBuilder();
  const text = (b || ($("cmd").value || "")).trim();
  if (!text) return;

  const r = await apiPost("/api/command", { text });
  if (!r.ok) alert(r.reason || "send failed");
}

async function fillTextFromBuilder() {
  const b = composeFromBuilder();
  if (!b) {
    alert("빌더 값이 비어있습니다. (색/방향/거리 확인)");
    return;
  }
  $("cmd").value = b;
}

let rec = null;
let recState = "idle";
let recChunks = [];
let recStream = null;

async function startRecording() {
  if (recState !== "idle") return;
  if (!navigator.mediaDevices?.getUserMedia) {
    alert("이 브라우저는 마이크 입력(getUserMedia)을 지원하지 않습니다.");
    return;
  }

  recStream = await navigator.mediaDevices.getUserMedia({ audio: true });
  recChunks = [];

  let mimeType = "";
  if (window.MediaRecorder?.isTypeSupported?.("audio/webm")) mimeType = "audio/webm";
  else if (window.MediaRecorder?.isTypeSupported?.("audio/ogg")) mimeType = "audio/ogg";

  rec = new MediaRecorder(recStream, mimeType ? { mimeType } : undefined);

  rec.ondataavailable = (e) => {
    if (e.data && e.data.size > 0) recChunks.push(e.data);
  };

  rec.onstop = async () => {
    try {
      recState = "transcribing";
      $("recState").textContent = "[transcribing]";
      const blob = new Blob(recChunks, { type: rec.mimeType || "audio/webm" });

      const fd = new FormData();
      fd.append("file", blob, "voice.webm");

      const r = await apiPost("/api/transcribe", fd, true);
      if (!r.ok) throw new Error(r.reason || "STT failed");

      const text = (r.text || "").trim();
      $("cmd").value = text;

      if (text) await sendCmd();
    } catch (e) {
      alert(String(e));
    } finally {
      recState = "idle";
      $("recState").textContent = "";
      if (recStream) {
        recStream.getTracks().forEach(t => t.stop());
        recStream = null;
      }
    }
  };

  rec.start();
  recState = "recording";
  $("recState").textContent = "[recording]";
}
function stopRecording() {
  if (recState !== "recording") return;
  try { rec.stop(); } catch {}
}
function toggleRec() {
  if (recState === "recording") stopRecording();
  else startRecording();
}

/*  image */
let detObjectUrlL = null;
let detObjectUrlR = null;
async function updateDetectionsImage(side) {
  const img = $(side === "left" ? "detImgL" : "detImgR");
  const ph  = $(side === "left" ? "detPlaceholderL" : "detPlaceholderR");

  try {
    const res = await fetch(`/api/debug/${side}/detections.jpg`, { cache: "no-store" });
    if (!res.ok) { if (ph) ph.style.display="flex"; if (img) img.src=""; return; }

    const blob = await res.blob();
    if (blob.size < 200) { if (ph) ph.style.display="flex"; if (img) img.src=""; return; }

    if (side === "left") {
      if (detObjectUrlL) URL.revokeObjectURL(detObjectUrlL);
      detObjectUrlL = URL.createObjectURL(blob);
      if (img) img.src = detObjectUrlL;
    } else {
      if (detObjectUrlR) URL.revokeObjectURL(detObjectUrlR);
      detObjectUrlR = URL.createObjectURL(blob);
      if (img) img.src = detObjectUrlR;
    }
    if (ph) ph.style.display = "none";
  } catch {
    if (ph) ph.style.display="flex";
    if (img) img.src="";
  }
}



async function updateImageById(url, imgId, phId) {
  const img = document.getElementById(imgId);
  const ph  = document.getElementById(phId);
  if (!img || !ph) {
    console.warn("[IMG] missing element", { url, imgId, phId, img: !!img, ph: !!ph });
    return false;
  }

  try {
    const res = await fetch(url, { cache: "no-store" });
    if (!res.ok) {
      ph.style.display = "flex";
      img.src = "";
      return false;
    }
    const blob = await res.blob();
    if (blob.size < 200) {
      ph.style.display = "flex";
      img.src = "";
      return false;
    }
    img.src = URL.createObjectURL(blob);
    ph.style.display = "none";
    return true;
  } catch (e) {
    ph.style.display = "flex";
    img.src = "";
    console.warn("[IMG] fetch error", url, e);
    return false;
  }
}

function pickLatest(meta, key /* "bbox_ts" or "pose_ts" */) {
  const L = meta?.left, R = meta?.right;

  const Lhas = !!L?.[`has_${key.startsWith("bbox") ? "bbox" : "pose"}`];
  const Rhas = !!R?.[`has_${key.startsWith("bbox") ? "bbox" : "pose"}`];

  const Lts = (Lhas ? (L?.[key] ?? -1) : -1);
  const Rts = (Rhas ? (R?.[key] ?? -1) : -1);

  if (Lts < 0 && Rts < 0) return null;
  return (Lts >= Rts) ? "left" : "right";
}

async function updateFpSlotsPartial() {
  const meta = await apiGet("/api/debug/fp_meta");

  const bboxSide = pickLatest(meta, "bbox_ts");
  const poseSide = pickLatest(meta, "pose_ts");

  // slot1: 최신 bbox
  if (bboxSide) {
    await updateImageById(`/api/debug/${bboxSide}/fp_bbox.jpg`, "fpImg1", "fpPh1");
  }

  // slot2: 최신 pose, 없으면 bbox로 임시 대체
  const side2 = poseSide || bboxSide;
  if (side2) {
    const url2 = poseSide
      ? `/api/debug/${side2}/fp_pose.jpg`
      : `/api/debug/${side2}/fp_bbox.jpg`;
    await updateImageById(url2, "fpImg2", "fpPh2");
  }
}

async function stopCurrent() {
  const r = await apiPost("/api/stop", { scope: "current", clear_queue: true });
  if (!r.ok) alert(r.reason || "stop failed");
}

window.addEventListener("DOMContentLoaded", () => {
  $("stopBtn").addEventListener("click", stopCurrent);
});

async function tick() {
  try {
    const j = await apiGet("/api/status");
    const online = (j?.ok === true);
    setOnline(online);

    const input_mode = j?.input_mode ??"";
    setInputMode(input_mode);

    setText("lastUpdate", fmtTime(j?.ts));
    setText("busy", String(j?.busy));
    setText("qsize", String(j?.queue_size));
    setText("input_mode", String(j?.input_mode));

    const mode = j?.current_mode ?? j?.input_mode ?? "";
    setModePill(mode);
    setText("modeNow", mode);

    const busy = j?.busy ?? "";
    setBusy(busy);


    const modeEl = $("mode");
    if (j?.input_mode && document.activeElement !== modeEl) {
      modeEl.value = j.input_mode;
    }



    setText("lastCommand", j?.last_command || "");
    setText("lastError", j?.last_error || "");
    setText("lastParse", j?.last_parse ? JSON.stringify(j.last_parse, null, 2) : "");
    setText("objects", j?.objects ? JSON.stringify(j.objects, null, 2) : "");
    setText("raw", JSON.stringify(j, null, 2));
    setText("execState", j?.exec_state ?? "-");
    setText("execStage", j?.exec_stage ?? "-");
    setText("curTarget", j?.current_target ?? "-");
    setText("curTool", j?.current_tool ?? "-");

    const si = j?.step_idx ?? 0;
    const st = j?.steps_total ?? 0;
    setText("curStep", (st > 0) ? `${si}/${st}` : "-");

    showErr("");

    //  좌/우 이미지 각각 업데이트
    await updateDetectionsImage("left");
    await updateDetectionsImage("right");

    // await updateFpSlotsByLatest();
    await updateFpSlotsPartial();


  } catch (e) {
    setOnline(false);
    showErr(String(e));
  }
}

window.addEventListener("DOMContentLoaded", () => {
  $("applyMode").addEventListener("click", applyMode);
  $("send").addEventListener("click", sendCmd);
  $("recBtn").addEventListener("click", toggleRec);

  // placeholder 초기 상태 (둘 다)
  if ($("detPlaceholderL")) $("detPlaceholderL").style.display = "flex";
  if ($("detPlaceholderR")) $("detPlaceholderR").style.display = "flex";
  if (document.getElementById("fpPh1")) document.getElementById("fpPh1").style.display="flex";
  if (document.getElementById("fpPh2")) document.getElementById("fpPh2").style.display="flex";


  $("bFill").addEventListener("click", fillTextFromBuilder);
  ["bColor","bDir","bDist","bUnit","bUse"].forEach(id => {
    $(id).addEventListener("input", updateBuilderPreview);
    $(id).addEventListener("change", updateBuilderPreview);
  });
  updateBuilderPreview();

  $("cmd").addEventListener("keydown", (e) => {
    if ((e.ctrlKey || e.metaKey) && e.key === "Enter") sendCmd();
  });

  tick();
  setInterval(tick, 1000);
});