const COUNTDOWN_MS = 3000;
const RECORD_MS = 2000;

const OUT_WIDTH = 640;
const OUT_HEIGHT = 480; // Rasio 4:3 sesuai kotak kamera UI
const OUT_ASPECT = OUT_WIDTH / OUT_HEIGHT;
const TARGET_FPS = 30;
const VIDEO_BITRATE_BPS = 2500000; // 2.5 Mbps untuk menjaga ketajaman video tanpa membebani latensi

const videoEl = document.getElementById("video");
const badgeEl = document.getElementById("statusBadge");
const statusTextEl = document.getElementById("statusText");
const recordBtn = document.getElementById("recordBtn");
const flipCamBtn = document.getElementById("flipCamBtn");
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
let camInitStarted = false;
let currentFacing = "user";
let processedStream = null;
let rafId = null;
let modelReady = false;
let busy = false;
let activeTab = "guide";

// State Kamus BISINDO
let dictItems = [];
let dictLoaded = false;
let selectedCategory = "Semua";
let searchQuery = "";
let currentModalItem = null;

const tabGuideBtn = document.getElementById("tabGuide");
const tabCameraBtn = document.getElementById("tabCamera");
const tabDictionaryBtn = document.getElementById("tabDictionary");
const guideViewEl = document.getElementById("guideView");
const cameraViewEl = document.getElementById("cameraView");
const dictionaryViewEl = document.getElementById("dictionaryView");
const startCameraPageBtn = document.getElementById("startCameraPageBtn");
const openDictFromGuideBtn = document.getElementById("openDictFromGuideBtn");
const openGuideBtn = document.getElementById("openGuideBtn");

const dictSearchEl = document.getElementById("dictSearch");
const dictFiltersEl = document.getElementById("dictFilters");
const dictGridEl = document.getElementById("dictGrid");
const dictEmptyEl = document.getElementById("dictEmpty");
const dictCountEl = document.getElementById("dictCount");

const dictModalEl = document.getElementById("dictModal");
const dictModalDialogEl = dictModalEl.querySelector(".dict-modal__dialog");
const dictModalBackdropEl = document.getElementById("dictModalBackdrop");
const modalMediaRowEl = document.getElementById("modalMediaRow");
const modalCloseBtn = document.getElementById("modalCloseBtn");
const modalWordEl = document.getElementById("modalWord");
const modalCategoryEl = document.getElementById("modalCategory");
const modalVideoEl = document.getElementById("modalVideo");
const modalVideoFallbackEl = document.getElementById("modalVideoFallback");
const modalFallbackTextEl = document.getElementById("modalFallbackText");
const modalDescEl = document.getElementById("modalDesc");
const modalDescMediaEl = document.getElementById("modalDescMedia");
const modalDescImgEl = document.getElementById("modalDescImg");

function setBadge(text, state = "default") {
  if (!badgeEl || !statusTextEl) return;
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
 * Menggambar 1 frame dari video ke canvas 4:3 (640x480):
 * - Browser modern sudah mengirim frame video dalam orientasi tegak (tanpa perlu rotasi manual)
 * - Jika lebih lebar dari 4:3 (misal 16:9 laptop): center-crop ke 4:3
 * - Jika lebih sempit dari 4:3 (misal portrait HP): pillarbox agar kepala, bahu & tangan tidak terpotong
 * - Terapkan cermin sesuai status mirrorToggle
 */
function renderFrameToCanvas() {
  const vw = videoEl.videoWidth;
  const vh = videoEl.videoHeight;

  if (vw > 0 && vh > 0 && videoEl.readyState >= 2) {
    const srcAspect = vw / vh;
    const isPortrait = vh > vw;
    const mode = srcAspect >= OUT_ASPECT ? "crop" : "pillarbox";

    procCtx.save();
    procCtx.fillStyle = "#0f172a";
    procCtx.fillRect(0, 0, OUT_WIDTH, OUT_HEIGHT);

    if (mirrorToggle.checked) {
      procCtx.translate(OUT_WIDTH, 0);
      procCtx.scale(-1, 1);
    }

    if (srcAspect >= OUT_ASPECT) {
      const cropH = vh;
      const cropW = vh * OUT_ASPECT;
      const cropX = (vw - cropW) / 2;
      procCtx.drawImage(videoEl, cropX, 0, cropW, cropH, 0, 0, OUT_WIDTH, OUT_HEIGHT);
    } else {
      const drawH = OUT_HEIGHT;
      const drawW = Math.round(OUT_HEIGHT * srcAspect);
      const drawX = Math.round((OUT_WIDTH - drawW) / 2);
      procCtx.drawImage(videoEl, 0, 0, vw, vh, drawX, 0, drawW, drawH);
    }
    procCtx.restore();

    // Preview sementara untuk verifikasi orientasi & dimensi stream
    const debugCanvas = document.getElementById("debugCanvas");
    if (debugCanvas) {
      const dctx = debugCanvas.getContext("2d");
      dctx.drawImage(procCanvas, 0, 0, debugCanvas.width, debugCanvas.height);
    }
    const debugInfo = document.getElementById("debugInfo");
    if (debugInfo) {
      debugInfo.textContent = `raw=${vw}x${vh} | portrait=${isPortrait} | mode=${mode}`;
    }
  }

  rafId = requestAnimationFrame(renderFrameToCanvas);
}

async function openCamera(facingMode) {
  // Stop track lama dulu: banyak HP Android gagal membuka 2 kamera sekaligus
  if (camStream) {
    camStream.getTracks().forEach((t) => t.stop());
    camStream = null;
  }

  const baseVideo = { width: { ideal: 1280 }, height: { ideal: 720 } };
  try {
    camStream = await navigator.mediaDevices.getUserMedia({
      video: { ...baseVideo, facingMode: { exact: facingMode } },
      audio: false,
    });
  } catch (_) {
    // Fallback ke ideal jika device tidak mendukung exact facingMode
    camStream = await navigator.mediaDevices.getUserMedia({
      video: { ...baseVideo, facingMode: { ideal: facingMode } },
      audio: false,
    });
  }

  videoEl.srcObject = camStream;
  await videoEl.play();

  // Mirror CSS hanya untuk preview kamera depan; frame mentah ke procCanvas/model tetap non-mirror
  // (kecuali jika user mengaktifkan mirrorToggle untuk tangan dominan kiri).
  const track = camStream.getVideoTracks()[0];
  const actualFacing = track?.getSettings?.().facingMode || facingMode;
  currentFacing = actualFacing;
  videoEl.classList.toggle("is-rear", actualFacing === "environment");

  if (flipCamBtn) {
    const cams = (await navigator.mediaDevices.enumerateDevices()).filter((d) => d.kind === "videoinput");
    flipCamBtn.hidden = cams.length < 2; // laptop 1 webcam: tombol tersembunyi
  }
}

async function startCamera() {
  if (camInitStarted) return;
  camInitStarted = true;
  try {
    await openCamera(currentFacing);

    if (!processedStream) {
      processedStream = procCanvas.captureStream(TARGET_FPS);
    }
    if (!rafId) {
      renderFrameToCanvas();
    }
  } catch (err) {
    camInitStarted = false;
    setBadge("Kamera gagal diakses", "warn");
    alert("Gagal membuka kamera: " + err.message);
  }
}

function initApp() {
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
    const options = { videoBitsPerSecond: VIDEO_BITRATE_BPS };
    if (mimeType) options.mimeType = mimeType;
    const recorder = new MediaRecorder(sourceStream, options);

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

if (flipCamBtn) {
  flipCamBtn.addEventListener("click", async () => {
    if (busy || !camInitStarted) return; // jangan ganti kamera saat countdown/rekam
    const prev = currentFacing;
    const next = prev === "user" ? "environment" : "user";
    flipCamBtn.disabled = true;
    try {
      await openCamera(next);
    } catch (err) {
      currentFacing = prev;
      await openCamera(prev).catch(() => {});
      alert("Gagal mengganti kamera: " + err.message);
    } finally {
      flipCamBtn.disabled = false;
    }
  });
}

recordBtn.addEventListener("click", startFlow);
document.addEventListener("keydown", (e) => {
  if (e.key === "Escape") {
    if (!dictModalEl.hidden) {
      closeDictModal();
      return;
    }
    if (!guideTooltipEl.hidden) {
      closeGuideTutorial(true);
      return;
    }
  }

  const tag = document.activeElement?.tagName;
  if (
    e.code === "Space" &&
    activeTab === "camera" &&
    dictModalEl.hidden &&
    tag !== "BUTTON" &&
    tag !== "INPUT"
  ) {
    e.preventDefault();
    startFlow();
  }
});

// ==================== FITUR KAMUS BISINDO ====================

function getCategoryBadgeClass(category) {
  if (category === "Kata Ganti") return "dict-badge--pronoun";
  if (category === "Kata Tanya") return "dict-badge--question";
  if (category === "Kata Kerja") return "dict-badge--verb";
  return "";
}

function switchTab(tabName) {
  if (tabName === activeTab) return;
  activeTab = tabName;

  const isGuide = tabName === "guide";
  const isCamera = tabName === "camera";
  const isDict = tabName === "dictionary";

  tabGuideBtn.classList.toggle("is-active", isGuide);
  tabCameraBtn.classList.toggle("is-active", isCamera);
  tabDictionaryBtn.classList.toggle("is-active", isDict);

  guideViewEl.hidden = !isGuide;
  cameraViewEl.hidden = !isCamera;
  dictionaryViewEl.hidden = !isDict;

  if (isCamera) {
    if (!camStream) {
      startCamera();
    } else {
      if (videoEl.paused) {
        videoEl.play().catch(() => {});
      }
      if (!rafId) {
        renderFrameToCanvas();
      }
    }
    maybeStartFirstVisitTutorial();
  } else {
    closeGuideTutorial(false);
    if (camStream && !videoEl.paused) {
      videoEl.pause();
    }
    if (rafId) {
      cancelAnimationFrame(rafId);
      rafId = null;
    }
    if (isDict && !dictLoaded) {
      loadDictionary();
    }
  }
}

async function loadDictionary() {
  try {
    const res = await fetch("./dictionary.json?v=2", { cache: "no-store" });
    if (!res.ok) throw new Error("Gagal memuat daftar kamus.");
    dictItems = await res.json();
    dictLoaded = true;
    renderDictionaryGrid();
  } catch (err) {
    dictGridEl.innerHTML = "";
    dictEmptyEl.hidden = false;
    dictEmptyEl.querySelector(".dict-empty__title").textContent = "Gagal memuat kamus";
    dictEmptyEl.querySelector(".dict-empty__desc").textContent = err.message;
  }
}

function renderDictionaryGrid() {
  const query = searchQuery.trim().toLowerCase();
  const filtered = dictItems.filter((item) => {
    const matchCategory = selectedCategory === "Semua" || item.category === selectedCategory;
    const matchQuery =
      !query ||
      item.word.toLowerCase().includes(query) ||
      item.summary.toLowerCase().includes(query) ||
      item.category.toLowerCase().includes(query);
    return matchCategory && matchQuery;
  });

  dictCountEl.textContent =
    filtered.length === dictItems.length
      ? `Menampilkan ${dictItems.length} kata`
      : `Menampilkan ${filtered.length} dari ${dictItems.length} kata`;

  dictGridEl.innerHTML = "";
  dictEmptyEl.hidden = filtered.length > 0;

  filtered.forEach((item) => {
    const card = document.createElement("button");
    card.type = "button";
    card.className = "dict-card";

    const top = document.createElement("div");
    top.className = "dict-card__top";

    const wordEl = document.createElement("span");
    wordEl.className = "dict-card__word";
    wordEl.textContent = item.word;

    const badgeEl = document.createElement("span");
    badgeEl.className = `dict-badge ${getCategoryBadgeClass(item.category)}`.trim();
    badgeEl.textContent = item.category;

    top.append(wordEl, badgeEl);

    const summaryEl = document.createElement("p");
    summaryEl.className = "dict-card__summary";
    summaryEl.textContent = item.summary;

    const actionEl = document.createElement("span");
    actionEl.className = "dict-card__action";
    actionEl.textContent = "Lihat video peraga →";

    card.append(top, summaryEl, actionEl);
    card.addEventListener("click", () => openDictModal(item));
    dictGridEl.appendChild(card);
  });
}

function openDictModal(item) {
  currentModalItem = item;
  modalWordEl.textContent = item.word;
  modalCategoryEl.textContent = item.category;
  modalCategoryEl.className = `dict-badge ${getCategoryBadgeClass(item.category)}`.trim();
  modalDescEl.textContent = item.description;

  if (item.image) {
    modalDescImgEl.src = item.image;
    modalDescImgEl.alt = `Ilustrasi posisi tangan untuk kata ${item.word}`;
    modalDescMediaEl.hidden = false;
    dictModalDialogEl.classList.add("has-hand-image");
    modalMediaRowEl.classList.add("has-hand-image");
  } else {
    modalDescMediaEl.hidden = true;
    modalDescImgEl.removeAttribute("src");
    modalDescImgEl.alt = "";
    dictModalDialogEl.classList.remove("has-hand-image");
    modalMediaRowEl.classList.remove("has-hand-image");
  }

  modalVideoFallbackEl.hidden = true;
  modalVideoEl.hidden = false;
  modalVideoEl.src = item.video;
  modalVideoEl.load();
  modalVideoEl.play().catch(() => {});

  dictModalEl.hidden = false;
  document.body.style.overflow = "hidden";
}

function closeDictModal() {
  modalVideoEl.pause();
  modalVideoEl.removeAttribute("src");
  modalVideoEl.load();
  modalDescMediaEl.hidden = true;
  modalDescImgEl.removeAttribute("src");
  modalDescImgEl.alt = "";
  dictModalDialogEl.classList.remove("has-hand-image");
  modalMediaRowEl.classList.remove("has-hand-image");
  dictModalEl.hidden = true;
  document.body.style.overflow = "";
}

modalDescImgEl.addEventListener("error", () => {
  modalDescMediaEl.hidden = true;
  dictModalDialogEl.classList.remove("has-hand-image");
  modalMediaRowEl.classList.remove("has-hand-image");
});

modalVideoEl.addEventListener("error", () => {
  if (!currentModalItem || dictModalEl.hidden) return;
  modalVideoEl.hidden = true;
  modalFallbackTextEl.textContent = `Video peraga untuk "${currentModalItem.word}" belum tersedia (${currentModalItem.video}).`;
  modalVideoFallbackEl.hidden = false;
});

startCameraPageBtn.addEventListener("click", () => {
  switchTab("camera");
  openGuideTutorial(0);
});

tabGuideBtn.addEventListener("click", () => switchTab("guide"));
tabCameraBtn.addEventListener("click", () => {
  switchTab("camera");
  openGuideTutorial(0);
});
tabDictionaryBtn.addEventListener("click", () => switchTab("dictionary"));
openDictFromGuideBtn.addEventListener("click", () => switchTab("dictionary"));

dictSearchEl.addEventListener("input", (e) => {
  searchQuery = e.target.value;
  renderDictionaryGrid();
});

dictFiltersEl.addEventListener("click", (e) => {
  const chip = e.target.closest(".filter-chip");
  if (!chip) return;
  selectedCategory = chip.dataset.category || "Semua";
  dictFiltersEl.querySelectorAll(".filter-chip").forEach((btn) => {
    btn.classList.toggle("is-active", btn === chip);
  });
  renderDictionaryGrid();
});

modalCloseBtn.addEventListener("click", closeDictModal);
dictModalBackdropEl.addEventListener("click", closeDictModal);

// ==================== TUTORIAL TOOLTIP INTERAKTIF ====================

const TUTORIAL_STORAGE_KEY = "katabisa_tutorial_seen_v1";

const guideTooltipEl = document.getElementById("guideTooltip");
const guideTooltipStepEl = document.getElementById("guideTooltipStep");
const guideTooltipTitleEl = document.getElementById("guideTooltipTitle");
const guideTooltipDescEl = document.getElementById("guideTooltipDesc");
const guideTooltipDotsEl = document.getElementById("guideTooltipDots");
const guidePrevBtn = document.getElementById("guidePrevBtn");
const guideNextBtn = document.getElementById("guideNextBtn");
const guideCloseBtn = document.getElementById("guideCloseBtn");

const GUIDE_STEPS = [
  {
    targetId: "cameraFrame",
    placement: "right",
    title: "Posisi di Depan Kamera",
    desc: "Pastikan setengah badan terlihat dengan jelas di dalam bingkai kamera sebelum mulai merekam."
  },
  {
    targetId: "recordBtn",
    placement: "left",
    title: "Tombol Mulai Rekam",
    desc: "Tekan 'Mulai Rekam' atau tombol Spasi pada keyboard jika ingin menerjemahkan gestur BISINDO."
  },
  {
    targetId: "cameraFooter",
    placement: "top",
    title: "Hitung Mundur & Durasi Rekam",
    desc: "Setelah tombol ditekan, ada hitung mundur 3 detik untuk bersiap, lalu sistem merekam gestur selama 2 detik."
  },
  {
    targetId: "mirrorToggleBox",
    placement: "left",
    title: "Opsi Tangan Dominan Kiri",
    desc: "Aktifkan sakelar ini jika Anda memperagakan gestur menggunakan tangan kiri sebagai tangan dominan."
  },
  {
    targetId: "resultCard",
    placement: "left",
    title: "Hasil Prediksi (Top 3)",
    desc: "Kata hasil terjemahan utama beserta 3 kemungkinan kata tertinggi dan persentasenya akan tampil di panel ini."
  },
  {
    targetId: "tabDictionary",
    placement: "bottom",
    title: "Daftar Kata & Contoh di Kamus",
    desc: "Contoh video peraga, posisi tangan, dan daftar kata yang dapat dikenali sistem tersedia pada menu Kamus Kata."
  }
];

let currentGuideStep = 0;

function clearGuideHighlights() {
  GUIDE_STEPS.forEach((item) => {
    const el = document.getElementById(item.targetId);
    if (el) el.classList.remove("is-tutorial-target");
  });
}

function positionGuideTooltip() {
  if (cameraViewEl.hidden || guideTooltipEl.hidden) return;
  const step = GUIDE_STEPS[currentGuideStep];
  const targetEl = document.getElementById(step.targetId);
  if (!targetEl || !guideTooltipEl) return;

  if (window.innerWidth <= 768) {
    guideTooltipEl.removeAttribute("data-placement");
    guideTooltipEl.style.top = "";
    guideTooltipEl.style.left = "";
    return;
  }

  const stageRect = cameraViewEl.getBoundingClientRect();
  const targetRect = targetEl.getBoundingClientRect();
  const tipWidth = guideTooltipEl.offsetWidth;
  const tipHeight = guideTooltipEl.offsetHeight;
  const gap = 14;

  const relTop = targetRect.top - stageRect.top;
  const relLeft = targetRect.left - stageRect.left;
  const relBottom = relTop + targetRect.height;

  let placement = step.placement;
  let top = 0;
  let left = 0;

  if (placement === "left" && relLeft - tipWidth - gap < 0) {
    placement = "bottom";
  }

  if (placement === "left") {
    left = relLeft - tipWidth - gap;
    top = relTop + (targetRect.height - tipHeight) / 2;
    top = Math.max(0, Math.min(top, Math.max(0, stageRect.height - tipHeight)));
    const arrowY = Math.max(18, Math.min(tipHeight - 28, relTop + targetRect.height / 2 - top - 6));
    guideTooltipEl.style.setProperty("--arrow-offset", `${arrowY}px`);
  } else if (placement === "right") {
    left = relLeft + targetRect.width + gap;
    top = relTop + (targetRect.height - tipHeight) / 2;
    top = Math.max(0, Math.min(top, Math.max(0, stageRect.height - tipHeight)));
    const arrowY = Math.max(18, Math.min(tipHeight - 28, relTop + targetRect.height / 2 - top - 6));
    guideTooltipEl.style.setProperty("--arrow-offset", `${arrowY}px`);
  } else if (placement === "top") {
    top = relTop - tipHeight - gap;
    left = relLeft + (targetRect.width - tipWidth) / 2;
    left = Math.max(0, Math.min(left, Math.max(0, stageRect.width - tipWidth)));
    const arrowX = Math.max(18, Math.min(tipWidth - 28, relLeft + targetRect.width / 2 - left - 6));
    guideTooltipEl.style.setProperty("--arrow-offset", `${arrowX}px`);
  } 
  else {
    placement = "bottom";
    top = relBottom + gap;
    left = relLeft + (targetRect.width - tipWidth) / 2;
    left = Math.max(0, Math.min(left, Math.max(0, stageRect.width - tipWidth)));
    const arrowX = Math.max(18, Math.min(tipWidth - 28, relLeft + targetRect.width / 2 - left - 6));
    guideTooltipEl.style.setProperty("--arrow-offset", `${arrowX}px`);
  }

  guideTooltipEl.setAttribute("data-placement", placement);
  guideTooltipEl.style.top = `${Math.round(top)}px`;
  guideTooltipEl.style.left = `${Math.round(left)}px`;
}

function renderGuideStep(index) {
  currentGuideStep = Math.max(0, Math.min(index, GUIDE_STEPS.length - 1));
  const step = GUIDE_STEPS[currentGuideStep];

  clearGuideHighlights();
  const activeEl = document.getElementById(step.targetId);
  if (activeEl) activeEl.classList.add("is-tutorial-target");

  guideTooltipStepEl.textContent = `Langkah ${currentGuideStep + 1} / ${GUIDE_STEPS.length}`;
  guideTooltipTitleEl.textContent = step.title;
  guideTooltipDescEl.textContent = step.desc;

  guidePrevBtn.hidden = currentGuideStep === 0;
  const isLast = currentGuideStep === GUIDE_STEPS.length - 1;
  guideNextBtn.textContent = isLast ? "Selesai" : "Berikutnya";

  guideTooltipDotsEl.innerHTML = "";
  GUIDE_STEPS.forEach((_, idx) => {
    const dot = document.createElement("button");
    dot.type = "button";
    dot.className = `guide-tooltip__dot${idx === currentGuideStep ? " is-active" : ""}`;
    dot.setAttribute("aria-label", `Langkah ${idx + 1}`);
    dot.addEventListener("click", () => renderGuideStep(idx));
    guideTooltipDotsEl.appendChild(dot);
  });

  requestAnimationFrame(() => positionGuideTooltip());
}

function openGuideTutorial(startIndex = 0) {
  guideTooltipEl.hidden = false;
  renderGuideStep(startIndex);
}

function closeGuideTutorial(markSeen = true) {
  guideTooltipEl.hidden = true;
  clearGuideHighlights();
  if (markSeen) {
    try {
      localStorage.setItem(TUTORIAL_STORAGE_KEY, "1");
    } catch (_) {}
  }
}

openGuideBtn.addEventListener("click", () => {
  if (activeTab !== "camera") {
    switchTab("camera");
  }
  openGuideTutorial(0);
});

guideCloseBtn.addEventListener("click", () => closeGuideTutorial(true));

guideNextBtn.addEventListener("click", () => {
  if (currentGuideStep >= GUIDE_STEPS.length - 1) {
    closeGuideTutorial(true);
  } else {
    renderGuideStep(currentGuideStep + 1);
  }
});

guidePrevBtn.addEventListener("click", () => {
  if (currentGuideStep > 0) {
    renderGuideStep(currentGuideStep - 1);
  }
});

window.addEventListener("resize", () => {
  if (!cameraViewEl.hidden && !guideTooltipEl.hidden) {
    positionGuideTooltip();
  }
});

function maybeStartFirstVisitTutorial() {
  try {
    if (!localStorage.getItem(TUTORIAL_STORAGE_KEY)) {
      openGuideTutorial(0);
    }
  } catch (_) {
    openGuideTutorial(0);
  }
}

initApp();
loadDictionary();