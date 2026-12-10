const COUNTDOWN_MS = 3000;
const RECORD_MS = 2000;

const OUT_WIDTH = 640;
const OUT_HEIGHT = 480; // Rasio 4:3 sesuai kotak kamera UI
const OUT_ASPECT = OUT_WIDTH / OUT_HEIGHT;
const TARGET_FPS = 30;

const videoEl = document.getElementById("video");
const badgeEl = document.getElementById("statusBadge");
const statusTextEl = document.getElementById("statusText");
const recordBtn = document.getElementById("recordBtn");
const mirrorToggle = document.getElementById("mirrorToggle");
const countdownEl = document.getElementById("countdownEl");
const countdownNumEl = document.getElementById("countdownNum");
const recEl = document.getElementById("recEl");

const heroWordEl = document.getElementById("heroWord");
const heroSubEl = document.getElementById("heroSub");

// Canvas tersembunyi untuk rotasi (portrait -> landscape) & crop 4:3
const procCanvas = document.createElement("canvas");
procCanvas.width = OUT_WIDTH;
procCanvas.height = OUT_HEIGHT;
const procCtx = procCanvas.getContext("2d", { alpha: false });

let camStream = null;
let processedStream = null;
let rafId = null;
let modelReady = false;
let busy = false;

function setBadge(text, state = "default") {
  statusTextEl.textContent = text;
  badgeEl.classList.remove("is-ready", "is-warn", "is-rec");
  if (state === "ready") badgeEl.classList.add("is-ready");
  else if (state === "warn") badgeEl.classList.add("is-warn");
  else if (state === "rec") badgeEl.classList.add("is-rec");
}

function setBtn(text, mode = "default", disabled = false) {
  recordBtn.textContent = text;
  recordBtn.disabled = disabled;
  recordBtn.classList.remove("is-recording", "is-processing");
  if (mode === "recording") recordBtn.classList.add("is-recording");
  else if (mode === "processing") recordBtn.classList.add("is-processing");
}

/**
 * Menggambar 1 frame dari video ke canvas 4:3:
 * - Jika HP berdiri (vw < vh), rotasi ke landscape dulu
 * - Crop bagian tengah agar pas rasio 4:3 tanpa gepeng/melar
 * - Terapkan cermin sesuai status mirrorToggle
 */
function renderFrameToCanvas() {
  const vw = videoEl.videoWidth;
  const vh = videoEl.videoHeight;

  if (vw > 0 && vh > 0 && videoEl.readyState >= 2) {
    const isPortrait = vh > vw;

    // Dimensi frame setelah diputar ke orientasi landscape
    const rotW = isPortrait ? vh : vw;
    const rotH = isPortrait ? vw : vh;
    const rotAspect = rotW / rotH;

    // Hitung area center-crop agar sesuai rasio 4:3
    let cropW = rotW;
    let cropH = rotH;
    let cropX = 0;
    let cropY = 0;

    if (rotAspect > OUT_ASPECT) {
      cropW = rotH * OUT_ASPECT;
      cropX = (rotW - cropW) / 2;
    } else if (rotAspect < OUT_ASPECT) {
      cropH = rotW / OUT_ASPECT;
      cropY = (rotH - cropH) / 2;
    }

    // Canvas sementara berisi frame yang sudah di-crop 4:3 (belum di-mirror)
    const tmpCanvas = renderFrameToCanvas._tmp || (renderFrameToCanvas._tmp = document.createElement("canvas"));
    if (tmpCanvas.width !== OUT_WIDTH || tmpCanvas.height !== OUT_HEIGHT) {
      tmpCanvas.width = OUT_WIDTH;
      tmpCanvas.height = OUT_HEIGHT;
    }
    const tctx = tmpCanvas.getContext("2d", { alpha: false });

    tctx.save();
    tctx.fillStyle = "#0f172a";
    tctx.fillRect(0, 0, OUT_WIDTH, OUT_HEIGHT);

    if (isPortrait) {
      // Rotasi 90 deg searah jarum jam agar orientasi mendatar
      const tempRot = renderFrameToCanvas._rot || (renderFrameToCanvas._rot = document.createElement("canvas"));
      if (tempRot.width !== rotW || tempRot.height !== rotH) {
        tempRot.width = rotW;
        tempRot.height = rotH;
      }
      const rctx = tempRot.getContext("2d", { alpha: false });
      rctx.save();
      rctx.translate(rotW / 2, rotH / 2);
      rctx.rotate(Math.PI / 2);
      rctx.drawImage(videoEl, -vw / 2, -vh / 2, vw, vh);
      rctx.restore();

      tctx.drawImage(tempRot, cropX, cropY, cropW, cropH, 0, 0, OUT_WIDTH, OUT_HEIGHT);
    } else {
      tctx.drawImage(videoEl, cropX, cropY, cropW, cropH, 0, 0, OUT_WIDTH, OUT_HEIGHT);
    }
    tctx.restore();

    // Gambar hasil akhir ke procCanvas (dengan opsi mirror jika switch aktif)
    procCtx.save();
    if (mirrorToggle.checked) {
      procCtx.translate(OUT_WIDTH, 0);
      procCtx.scale(-1, 1);
    }
    procCtx.drawImage(tmpCanvas, 0, 0, OUT_WIDTH, OUT_HEIGHT);
    procCtx.restore();
  }

  rafId = requestAnimationFrame(renderFrameToCanvas);
}

async function initApp() {
  try {
    camStream = await navigator.mediaDevices.getUserMedia({
      video: {
        width: { ideal: 1280 },
        height: { ideal: 720 },
        facingMode: "user",
      },
      audio: false,
    });
    videoEl.srcObject = camStream;
    await videoEl.play();

    processedStream = procCanvas.captureStream(TARGET_FPS);
    if (!rafId) {
      renderFrameToCanvas();
    }
  } catch (err) {
    setBadge("Kamera gagal diakses", "warn");
    alert("Gagal membuka kamera: " + err.message);
    return;
  }

  const timer = setInterval(async () => {
    try {
      const res = await fetch("/api/health");
      const data = await res.json();
      if (data.ready) {
        clearInterval(timer);
        modelReady = true;
        setBtn("Mulai Rekam (Spasi)", "default", false);
        setBadge("Model Siap | Tekan SPASI", "ready");
      }
    } catch (_) {}
  }, 500);
}

function pickMimeType() {
  const candidates = [
    "video/webm;codecs=vp9",
    "video/webm;codecs=vp8",
    "video/webm",
    "video/mp4",
  ];
  return candidates.find((type) => MediaRecorder.isTypeSupported(type)) || "";
}

function recordClip(durationMs) {
  return new Promise((resolve, reject) => {
    const sourceStream = processedStream || camStream;
    const mimeType = pickMimeType();
    const recorder = mimeType
      ? new MediaRecorder(sourceStream, { mimeType })
      : new MediaRecorder(sourceStream);

    const chunks = [];
    recorder.ondataavailable = (e) => {
      if (e.data && e.data.size > 0) chunks.push(e.data);
    };
    recorder.onerror = (e) => reject(e.error || new Error("Gagal merekam"));
    recorder.onstop = () => {
      const ext = (recorder.mimeType || "").includes("mp4") ? "mp4" : "webm";
      const blob = new Blob(chunks, { type: recorder.mimeType || "video/webm" });
      resolve({ blob, ext });
    };

    recorder.start();
    setTimeout(() => {
      if (recorder.state !== "inactive") recorder.stop();
    }, durationMs);
  });
}

function renderResult(data) {
  for (let i = 0; i < 3; i++) {
    const item = data.top3[i];
    const wordNode = document.getElementById(`word${i}`);
    const pctNode = document.getElementById(`pct${i}`);
    const barNode = document.getElementById(`bar${i}`);

    if (item) {
      wordNode.textContent = item.word;
      pctNode.textContent = `${item.percent.toFixed(1)}%`;
      barNode.style.width = `${Math.min(100, Math.max(0, item.percent))}%`;
    } else {
      wordNode.textContent = "-";
      pctNode.textContent = "0.0%";
      barNode.style.width = "0%";
    }
  }

  heroWordEl.textContent = String(data.best_word || "").toUpperCase();
  heroWordEl.classList.remove("is-ok", "is-low");

  if (data.low_confidence) {
    heroWordEl.classList.add("is-low");
    heroSubEl.textContent = `Confidence rendah (${data.best_percent.toFixed(1)}%) — coba ulangi`;
    setBadge("Confidence rendah, coba lagi", "warn");
  } else {
    heroWordEl.classList.add("is-ok");
    heroSubEl.textContent = `Akurasi keyakinan: ${data.best_percent.toFixed(1)}%`;
    setBadge(`Terdeteksi: ${data.best_word}`, "ready");
  }
}

async function startFlow() {
  if (!modelReady || busy) return;
  busy = true;
  setBtn("Bersiap...", "processing", true);

  // 1. Countdown 3 detik
  const cdStart = Date.now();
  countdownEl.classList.add("is-active");
  while (true) {
    const rem = COUNTDOWN_MS - (Date.now() - cdStart);
    if (rem <= 0) break;
    const sec = Math.max(1, Math.ceil(rem / 1000));
    countdownNumEl.textContent = String(sec);
    setBadge(`Bersiap... ${(rem / 1000).toFixed(1)} dtk`, "warn");
    await new Promise((r) => setTimeout(r, 80));
  }
  countdownEl.classList.remove("is-active");

  // 2. Rekam 2 detik
  recEl.classList.add("is-active");
  setBtn("Merekam (2 dtk)...", "recording", true);
  setBadge("Merekam gerakan...", "rec");

  let clip;
  try {
    clip = await recordClip(RECORD_MS);
  } catch (err) {
    recEl.classList.remove("is-active");
    setBadge("Gagal merekam", "warn");
    alert(err.message);
    busy = false;
    setBtn("Mulai Rekam (Spasi)", "default", false);
    return;
  }
  recEl.classList.remove("is-active");

  // 3. Kirim klip video ke backend API
  // Karena mirror sudah diterapkan pada procCanvas saat mirrorToggle aktif,
  // kirim mirror="false" ke backend agar tidak di-flip dua kali.
  setBtn("Memproses...", "processing", true);
  setBadge("Memproses gerakan...", "default");

  const formData = new FormData();
  formData.append("video", clip.blob, `peraga_2s.${clip.ext}`);
  formData.append("mirror", "false");

  try {
    const res = await fetch("/api/predict", {
      method: "POST",
      body: formData,
    });
    const payload = await res.json();

    if (!res.ok) {
      throw new Error(payload.detail || "Gagal memproses prediksi.");
    }

    renderResult(payload);
  } catch (err) {
    setBadge(err.message, "warn");
    heroSubEl.textContent = err.message;
  } finally {
    busy = false;
    setBtn("Mulai Rekam (Spasi)", "default", false);
  }
}

recordBtn.addEventListener("click", startFlow);
document.addEventListener("keydown", (e) => {
  if (e.code === "Space" && document.activeElement.tagName !== "BUTTON") {
    e.preventDefault();
    startFlow();
  }
});

initApp();