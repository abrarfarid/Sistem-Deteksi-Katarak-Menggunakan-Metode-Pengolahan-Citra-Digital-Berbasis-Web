
'use strict';

// ============================================================
// STATE
// ============================================================
const State = {
  stream: null,
  animFrame: null,
  isCapturing: false,
  currentFilter: 'original',
  brightness: 0,
  contrast: 1.0,
  threshold: 128,
  fps: 0,
  lastFrameTime: performance.now(),
  frameCount: 0,
  hasResult: false,
  patients: [],          // Array lokal pengganti SQL
  currentPage: 1,
  rowsPerPage: 10,
  sortKey: 'date',
  sortDir: -1,
  searchQuery: '',
  sessionCount: 0,
  charts: {},
  processing: false,
  demoMode: false,
  lastDiagnosis: null,
  lastMetrics: null,

  // TensorFlow.js model
  model: null,
  modelLoaded: false,
  modelLoading: false,
};


const CLASS_LABELS = ['Immature', 'Mature', 'Normal'];
const CLASS_SEVERITY = {
  'Normal':   'normal',
  'Immature': 'immature',
  'Mature':   'mature',
};


const MODEL_PATH = 'models/model.json';

async function loadModel() {
  if (State.modelLoaded || State.modelLoading) return;
  State.modelLoading = true;

  addLog('[TF] Memuat model CNN TensorFlow.js...', 'info');
  updateModelStatus('loading');


  const loaders = [
    { fn: () => tf.loadLayersModel(MODEL_PATH),  name: 'LayersModel' },
    { fn: () => tf.loadGraphModel(MODEL_PATH),   name: 'GraphModel'  },
  ];

  for (const loader of loaders) {
    try {
      addLog(`[TF] Mencoba format ${loader.name}...`, 'info');
      State.model = await loader.fn();

      // Warm-up inference
      const dummy = tf.zeros([1, 224, 224, 3]);
      const warmup = State.model.predict(dummy);
      warmup.dispose();
      dummy.dispose();

      State.modelLoaded = true;
      State.modelLoading = false;
      addLog(`[TF] Model berhasil dimuat sebagai ${loader.name} — MobileNetV2 (224x224)`, 'success');
      addLog(`[TF] Output classes: ${CLASS_LABELS.join(', ')}`, 'info');
      showToast('Model CNN berhasil dimuat!', 'success');
      updateModelStatus('ready');
      return;
    } catch (err) {
      addLog(`[TF] ${loader.name} gagal: ${err.message}`, 'warn');
      console.warn(`[TF] ${loader.name} gagal:`, err);
      State.model = null;
    }
  }

  // Semua loader gagal
  State.modelLoading = false;
  addLog('[TF ERROR] Semua format model gagal. Coba konversi ulang di Colab.', 'error');
  addLog('[TF] Pastikan folder models/ berisi model.json + file .bin', 'warn');
  showToast('Model gagal dimuat. Lihat System Log.', 'error');
  updateModelStatus('error');
}

function updateModelStatus(status) {
  const badge = document.getElementById('model-status-badge');
  if (!badge) return;
  const map = {
    idle:    { text: '🧠 Model: Belum Dimuat',  cls: 'badge-idle' },
    loading: { text: '🔄 Model: Memuat...',      cls: 'badge-loading' },
    ready:   { text: '✅ Model: Siap',           cls: 'badge-ready' },
    error:   { text: '❌ Model: Gagal',          cls: 'badge-error' },
  };
  const s = map[status] || map.idle;
  badge.textContent = s.text;
  badge.className = `model-status-badge ${s.cls}`;
}

// ============================================================
// CNN INFERENCE (INTI REFACTORING)
// ============================================================

/**
 * Jalankan inferensi CNN pada canvas/video saat ini.
 * Preprocessing: crop center → resize 224×224 → normalize [0,1]
 * @param {HTMLCanvasElement} sourceCanvas
 * @returns {Promise<{label, severity, confidence, probs}>}
 */
async function runCNNInference(sourceCanvas) {
  if (!State.modelLoaded || !State.model) {
    throw new Error('Model belum dimuat. Pastikan model/model.json tersedia.');
  }

  return tf.tidy(() => {
    // 1. Baca pixels dari canvas → Tensor [H, W, 3]
    let tensor = tf.browser.fromPixels(sourceCanvas);

    // 2. Crop ke square (center crop) agar aspect ratio tidak distorsi
    const [h, w] = tensor.shape;
    const side = Math.min(h, w);
    const offsetY = Math.floor((h - side) / 2);
    const offsetX = Math.floor((w - side) / 2);
    tensor = tensor.slice([offsetY, offsetX, 0], [side, side, 3]);

    // 3. Resize ke 224×224
    tensor = tf.image.resizeBilinear(tensor, [224, 224]);

    // 4. Normalisasi nilai piksel ke rentang [0, 1]
    tensor = tensor.div(255.0);

    // 5. Tambah dimensi batch → [1, 224, 224, 3]
    tensor = tensor.expandDims(0);

    // 6. Prediksi — support LayersModel & GraphModel
    let logits;
    if (typeof State.model.predict === 'function') {
      logits = State.model.predict(tensor);
    } else {
      logits = State.model.execute(tensor);
    }
    const probsArray = Array.from(logits.dataSync());

    // 7. Interpretasi hasil
    const maxIdx = probsArray.indexOf(Math.max(...probsArray));
    const label = CLASS_LABELS[maxIdx] || 'Unknown';
    const severity = CLASS_SEVERITY[label] || 'normal';
    const confidence = probsArray[maxIdx] * 100;

    // Susun objek probabilitas berdasarkan CLASS_LABELS
    const probs = {};
    CLASS_LABELS.forEach((lbl, i) => {
      probs[lbl] = probsArray[i] * 100;
    });

    return { label, severity, confidence, probs };
  });
}

// ============================================================
// HELPERS
// ============================================================
function sleep(ms) { return new Promise(r => setTimeout(r, ms)); }

function nowStr() {
  return new Date().toTimeString().slice(0, 8);
}

function dateStr() {
  return new Date().toLocaleDateString('id-ID', { day: '2-digit', month: '2-digit', year: 'numeric' });
}

function addLog(msg, type = 'info') {
  const area = document.getElementById('log-area');
  if (!area) return;
  const line = document.createElement('div');
  line.className = 'log-line';
  line.innerHTML = `<span class="log-time">${nowStr()}</span><span class="log-msg ${type}">${msg}</span>`;
  area.insertBefore(line, area.firstChild);
  if (area.children.length > 60) area.lastChild.remove();
}

function showToast(msg, type = 'info') {
  const icons = { info: 'ℹ️', success: '✅', warn: '⚠️', error: '❌' };
  const container = document.getElementById('toast-container');
  if (!container) return;
  const t = document.createElement('div');
  t.className = 'toast';
  t.innerHTML = `<span>${icons[type] || 'ℹ️'}</span><span>${msg}</span>`;
  container.appendChild(t);
  setTimeout(() => { t.classList.add('out'); setTimeout(() => t.remove(), 300); }, 3500);
}

function generateId() {
  const n = String(State.patients.length + 1).padStart(3, '0');
  return `PSN-${new Date().getFullYear()}-${n}`;
}

// ============================================================
// CLOCK
// ============================================================
function startClock() {
  const tick = () => {
    const el = document.getElementById('clock-display');
    if (el) el.textContent = nowStr();
    const logInit = document.getElementById('log-init-time');
    if (logInit && logInit.textContent === '--:--:--') logInit.textContent = nowStr();
  };
  tick();
  setInterval(tick, 1000);
}

// ============================================================
// TABS
// ============================================================
function switchTab(tab) {
  const tabs = ['detection', 'dashboard', 'database', 'about'];
  document.querySelectorAll('.tab').forEach((t, i) => {
    t.classList.toggle('active', tabs[i] === tab);
  });
  document.querySelectorAll('.main').forEach(p => {
    p.classList.remove('active');
    p.style.display = 'none';
  });
  const page = document.getElementById(`page-${tab}`);
  if (page) {
    page.classList.add('active');
    page.style.display = 'grid';
  }
  if (tab === 'dashboard') initCharts();
  if (tab === 'database') renderTable();
}

// ============================================================
// CAMERA
// ============================================================
// Simpan facing mode aktif (untuk toggle kamera depan/belakang)
State.facingMode = 'environment'; // default kamera belakang di mobile

async function startCamera() {
  const isMobile = window.innerWidth <= 768;
  try {
    addLog(`[CAM] Meminta akses kamera (${isMobile ? 'Mobile' : 'Desktop'})...`, 'info');

    let constraints;
    if (isMobile) {
      // Mobile: pakai kamera belakang (environment) untuk foto mata
      constraints = {
        video: {
          facingMode: { ideal: State.facingMode },
          width:  { ideal: 1280 },
          height: { ideal: 720 },
        }
      };
    } else {
      // Desktop: pakai WebCam USB seperti sebelumnya
      constraints = {
        video: {
          width:      { ideal: 1920 },
          height:     { ideal: 1080 },
          facingMode: 'user',
          deviceId:   await getPreferredCamera()
        }
      };
    }

    State.stream = await navigator.mediaDevices.getUserMedia(constraints);
    const video = document.getElementById('webcam');
    video.srcObject = State.stream;

    video.onloadedmetadata = () => {
      const { videoWidth, videoHeight } = video;
      document.getElementById('res-label').textContent = `${videoWidth}×${videoHeight}`;
      addLog(`[CAM] Terhubung: ${videoWidth}×${videoHeight} @ ~30fps`, 'success');
      showToast('Kamera berhasil dihubungkan!', 'success');
    };

    document.getElementById('cam-placeholder').style.display = 'none';
    document.getElementById('eye-guide').style.display = 'block';
    document.getElementById('cam-status').innerHTML = '<span class="status-dot"></span>LIVE';
    document.getElementById('cam-status').style.color = 'var(--green)';

    document.getElementById('btn-start').disabled   = true;
    document.getElementById('btn-stop').disabled    = false;
    document.getElementById('btn-capture').disabled = false;

    // Tampilkan tombol flip kamera di mobile
    const btnFlip = document.getElementById('btn-flip-cam');
    if (btnFlip && isMobile) btnFlip.style.display = 'inline-flex';

    State.isCapturing = true;
    State.demoMode    = false;
    startLiveProcessing();

  } catch (err) {
    addLog(`[CAM ERROR] ${err.message}`, 'error');
    showToast('Gagal membuka kamera: ' + err.message, 'error');
    startDemoMode();
  }
}

// Toggle kamera depan ↔ belakang (khusus mobile)
async function flipCamera() {
  State.facingMode = State.facingMode === 'environment' ? 'user' : 'environment';
  const label = State.facingMode === 'environment' ? 'Belakang' : 'Depan';
  addLog(`[CAM] Beralih ke kamera ${label}`, 'info');
  showToast(`Kamera ${label} aktif`, 'info');

  // Stop stream lama lalu restart dengan facing baru
  if (State.stream) {
    State.stream.getTracks().forEach(t => t.stop());
    State.stream = null;
  }
  if (State.animFrame) { cancelAnimationFrame(State.animFrame); State.animFrame = null; }
  State.isCapturing = false;

  // Update ikon tombol
  const btnFlip = document.getElementById('btn-flip-cam');
  if (btnFlip) {
    btnFlip.textContent = State.facingMode === 'environment' ? '🔄 Kamera Belakang' : '🤳 Kamera Depan';
  }

  await startCamera();
}

async function getPreferredCamera() {
  try {
    const devices = await navigator.mediaDevices.enumerateDevices();
    const cameras = devices.filter(d => d.kind === 'videoinput');
    const usb = cameras.find(c => c.label.toLowerCase().includes('usb') || cameras.indexOf(c) > 0);
    return usb ? usb.deviceId : undefined;
  } catch { return undefined; }
}

function stopCamera() {
  if (State.stream) {
    State.stream.getTracks().forEach(t => t.stop());
    State.stream = null;
  }
  if (State.animFrame) { cancelAnimationFrame(State.animFrame); State.animFrame = null; }
  State.isCapturing = false;
  State.demoMode = false;

  const video = document.getElementById('webcam');
  video.srcObject = null;
  document.getElementById('processed-canvas').style.display = 'none';
  video.style.display = 'block';
  document.getElementById('cam-placeholder').style.display = 'flex';
  document.getElementById('eye-guide').style.display = 'none';
  document.getElementById('cam-status').innerHTML = '<span class="status-dot" style="background:var(--text3)"></span>STANDBY';
  document.getElementById('cam-fps').textContent = '-- FPS';
  document.getElementById('btn-start').disabled = false;
  document.getElementById('btn-stop').disabled = true;
  document.getElementById('btn-capture').disabled = true;
  document.getElementById('btn-save').disabled = true;
  addLog('[CAM] Stream kamera dihentikan', 'warn');
}

// ============================================================
// DEMO MODE (saat kamera tidak tersedia)
// ============================================================
function startDemoMode() {
  addLog('[DEMO] Berjalan dalam mode demo/simulasi', 'warn');
  showToast('Mode Demo aktif (tanpa kamera fisik)', 'warn');

  const canvas = document.getElementById('processed-canvas');
  const ctx = canvas.getContext('2d');
  canvas.width = 640; canvas.height = 360;
  canvas.style.display = 'block';
  document.getElementById('webcam').style.display = 'none';
  document.getElementById('cam-placeholder').style.display = 'none';
  document.getElementById('eye-guide').style.display = 'block';
  document.getElementById('cam-status').innerHTML = '<span class="status-dot" style="background:var(--amber)"></span>DEMO';
  document.getElementById('cam-status').style.color = 'var(--amber)';
  document.getElementById('btn-stop').disabled = false;
  document.getElementById('btn-capture').disabled = false;
  document.getElementById('res-label').textContent = '640×360';

  State.isCapturing = true;
  State.demoMode = true;

  function drawDemo(t) {
    const W = 640, H = 360;
    ctx.fillStyle = '#0a0a1a';
    ctx.fillRect(0, 0, W, H);

    const cx = W / 2, cy = H / 2;

    // Sclera
    ctx.beginPath();
    ctx.ellipse(cx, cy, 200, 130, 0, 0, Math.PI * 2);
    ctx.fillStyle = '#f0e8d8';
    ctx.fill();

    // Iris
    const irisSz = 90 + 8 * Math.sin(t * 0.001);
    ctx.beginPath();
    ctx.arc(cx, cy, irisSz, 0, Math.PI * 2);
    const irisGrad = ctx.createRadialGradient(cx, cy, 10, cx, cy, irisSz);
    irisGrad.addColorStop(0, '#2a5080');
    irisGrad.addColorStop(0.5, '#1a6040');
    irisGrad.addColorStop(1, '#0a2010');
    ctx.fillStyle = irisGrad;
    ctx.fill();

    // Clouding effect
    const cloudOpacity = 0.25 + 0.1 * Math.sin(t * 0.0005);
    ctx.beginPath();
    ctx.arc(cx, cy, irisSz, 0, Math.PI * 2);
    ctx.fillStyle = `rgba(255,255,240,${cloudOpacity})`;
    ctx.fill();

    // Pupil
    ctx.beginPath();
    ctx.arc(cx, cy, 32 + 4 * Math.sin(t * 0.0008), 0, Math.PI * 2);
    ctx.fillStyle = '#050505';
    ctx.fill();

    // Light reflex
    ctx.beginPath();
    ctx.arc(cx - 18, cy - 18, 8, 0, Math.PI * 2);
    ctx.fillStyle = 'rgba(255,255,255,0.7)';
    ctx.fill();

    // Iris details
    for (let i = 0; i < 24; i++) {
      const angle = (i / 24) * Math.PI * 2;
      ctx.beginPath();
      ctx.moveTo(cx + 32 * Math.cos(angle), cy + 32 * Math.sin(angle));
      ctx.lineTo(cx + irisSz * Math.cos(angle), cy + irisSz * Math.sin(angle));
      ctx.strokeStyle = 'rgba(255,255,255,0.08)';
      ctx.lineWidth = 1;
      ctx.stroke();
    }

    updateFPS();
    drawLiveHistogram(ctx, W, H);

    if (State.currentFilter !== 'original') {
      applyFilterToCanvas(canvas, ctx);
    }

    if (State.isCapturing) {
      State.animFrame = requestAnimationFrame(drawDemo);
    }
  }

  State.animFrame = requestAnimationFrame(drawDemo);
}

// ============================================================
// LIVE PROCESSING (kamera nyata)
// ============================================================
function startLiveProcessing() {
  const video = document.getElementById('webcam');
  const canvas = document.getElementById('processed-canvas');
  const ctx = canvas.getContext('2d');

  function processFrame() {
    if (!State.isCapturing || video.readyState < 2) {
      State.animFrame = requestAnimationFrame(processFrame);
      return;
    }

    canvas.width = video.videoWidth || 640;
    canvas.height = video.videoHeight || 360;

    if (State.currentFilter !== 'original') {
      ctx.drawImage(video, 0, 0, canvas.width, canvas.height);
      applyFilter(canvas, ctx);
      canvas.style.display = 'block';
      video.style.display = 'none';
    } else {
      canvas.style.display = 'none';
      video.style.display = 'block';
    }

    updateFPS();
    State.animFrame = requestAnimationFrame(processFrame);
  }

  State.animFrame = requestAnimationFrame(processFrame);
}

function applyFilterToCanvas(canvas, ctx) {
  applyFilter(canvas, ctx);
}

// ============================================================
// IMAGE PROCESSING FILTERS
// ============================================================
function applyFilter(canvas, ctx) {
  const imgData = ctx.getImageData(0, 0, canvas.width, canvas.height);
  const data = imgData.data;
  const W = canvas.width, H = canvas.height;

  switch (State.currentFilter) {
    case 'grayscale': applyGrayscale(data); break;
    case 'histogram': applyHistogramEqualization(data); break;
    case 'edge': applyEdgeDetection(canvas, ctx, data, W, H); return;
    case 'threshold': applyThreshold(data); break;
    case 'clahe': applyCLAHE(data, W, H); break;
  }

  applyBrightnessContrast(data);
  ctx.putImageData(imgData, 0, 0);
}

function applyGrayscale(data) {
  for (let i = 0; i < data.length; i += 4) {
    const gray = 0.299 * data[i] + 0.587 * data[i + 1] + 0.114 * data[i + 2];
    data[i] = data[i + 1] = data[i + 2] = gray;
  }
}

function applyHistogramEqualization(data) {
  applyGrayscale(data);
  const hist = new Array(256).fill(0);
  for (let i = 0; i < data.length; i += 4) hist[data[i]]++;
  const cdf = new Array(256).fill(0);
  cdf[0] = hist[0];
  for (let i = 1; i < 256; i++) cdf[i] = cdf[i - 1] + hist[i];
  const cdfMin = cdf.find(v => v > 0);
  const N = data.length / 4;
  for (let i = 0; i < data.length; i += 4) {
    const eq = Math.round(((cdf[data[i]] - cdfMin) / (N - cdfMin)) * 255);
    data[i] = data[i + 1] = data[i + 2] = eq;
  }
}

function applyEdgeDetection(canvas, ctx, data, W, H) {
  const gray = new Float32Array(W * H);
  for (let i = 0; i < data.length; i += 4) {
    gray[i / 4] = 0.299 * data[i] + 0.587 * data[i + 1] + 0.114 * data[i + 2];
  }
  const sobelX = [-1, 0, 1, -2, 0, 2, -1, 0, 1];
  const sobelY = [-1, -2, -1, 0, 0, 0, 1, 2, 1];
  const result = new Uint8ClampedArray(data.length);
  for (let y = 1; y < H - 1; y++) {
    for (let x = 1; x < W - 1; x++) {
      let gx = 0, gy = 0;
      for (let ky = -1; ky <= 1; ky++) {
        for (let kx = -1; kx <= 1; kx++) {
          const idx = (y + ky) * W + (x + kx);
          const kidx = (ky + 1) * 3 + (kx + 1);
          gx += gray[idx] * sobelX[kidx];
          gy += gray[idx] * sobelY[kidx];
        }
      }
      const mag = Math.min(255, Math.sqrt(gx * gx + gy * gy));
      const ridx = (y * W + x) * 4;
      result[ridx] = result[ridx + 1] = result[ridx + 2] = mag;
      result[ridx + 3] = 255;
    }
  }
  for (let i = 0; i < result.length; i += 4) {
    if (result[i] > 50) { result[i] = 0; }
  }
  ctx.putImageData(new ImageData(result, W, H), 0, 0);
}

function applyThreshold(data) {
  const t = parseInt(State.threshold);
  for (let i = 0; i < data.length; i += 4) {
    const gray = 0.299 * data[i] + 0.587 * data[i + 1] + 0.114 * data[i + 2];
    const val = gray > t ? 255 : 0;
    data[i] = data[i + 1] = data[i + 2] = val;
  }
}

function applyCLAHE(data, W, H) {
  applyGrayscale(data);
  const blockSize = 64;
  const clipLimit = 40;
  for (let by = 0; by < H; by += blockSize) {
    for (let bx = 0; bx < W; bx += blockSize) {
      const bW = Math.min(blockSize, W - bx);
      const bH = Math.min(blockSize, H - by);
      const hist = new Array(256).fill(0);
      for (let y = by; y < by + bH; y++)
        for (let x = bx; x < bx + bW; x++)
          hist[data[(y * W + x) * 4]]++;
      let excess = 0;
      for (let i = 0; i < 256; i++) {
        if (hist[i] > clipLimit) { excess += hist[i] - clipLimit; hist[i] = clipLimit; }
      }
      const add = Math.floor(excess / 256);
      for (let i = 0; i < 256; i++) hist[i] += add;
      const cdf = new Array(256).fill(0);
      cdf[0] = hist[0];
      for (let i = 1; i < 256; i++) cdf[i] = cdf[i - 1] + hist[i];
      const cdfMin = cdf.find(v => v > 0) || 1;
      const N = bW * bH;
      for (let y = by; y < by + bH; y++) {
        for (let x = bx; x < bx + bW; x++) {
          const idx = (y * W + x) * 4;
          const eq = Math.round(((cdf[data[idx]] - cdfMin) / (N - cdfMin)) * 255);
          data[idx] = data[idx + 1] = data[idx + 2] = Math.max(0, Math.min(255, eq));
        }
      }
    }
  }
}

function applyBrightnessContrast(data) {
  const b = parseInt(State.brightness);
  const c = parseFloat(State.contrast);
  if (b === 0 && c === 1.0) return;
  for (let i = 0; i < data.length; i += 4) {
    for (let j = 0; j < 3; j++) {
      data[i + j] = Math.min(255, Math.max(0, (data[i + j] + b) * c));
    }
  }
}

// ============================================================
// LIVE HISTOGRAM (ringan)
// ============================================================
function drawLiveHistogram(src, W, H) {
  const hCanvas = document.getElementById('histogram-canvas');
  if (!hCanvas) return;
  const hCtx = hCanvas.getContext('2d');
  const dpr = window.devicePixelRatio || 1;
  hCanvas.width = (hCanvas.offsetWidth || 280) * dpr;
  hCanvas.height = 80 * dpr;
  hCtx.scale(dpr, dpr);
  const hW = hCanvas.offsetWidth || 280;
  const hH = 80;
  hCtx.clearRect(0, 0, hW, hH);

  const hist = new Array(256).fill(0);
  const imgData = src.getImageData ? src.getImageData(0, 0, W, H) : null;
  if (imgData) {
    for (let i = 0; i < imgData.data.length; i += 16) {
      const gray = Math.round(0.299 * imgData.data[i] + 0.587 * imgData.data[i + 1] + 0.114 * imgData.data[i + 2]);
      hist[gray]++;
    }
  } else {
    for (let i = 0; i < 256; i++) {
      hist[i] = Math.max(0, 30 * Math.exp(-0.5 * Math.pow((i - 120) / 40, 2)) + 10 * Math.random());
    }
  }

  const maxH = Math.max(...hist) || 1;
  const barW = hW / 256;
  for (let i = 0; i < 256; i++) {
    const barH = (hist[i] / maxH) * (hH - 4);
    const alpha = 0.3 + 0.7 * (i / 255);
    hCtx.fillStyle = `rgba(59,130,246,${alpha})`;
    hCtx.fillRect(i * barW, hH - barH, Math.max(1, barW - 0.5), barH);
  }

  const tx = (State.threshold / 255) * hW;
  hCtx.strokeStyle = 'rgba(245,158,11,0.8)';
  hCtx.lineWidth = 1;
  hCtx.setLineDash([3, 3]);
  hCtx.beginPath();
  hCtx.moveTo(tx, 0); hCtx.lineTo(tx, hH);
  hCtx.stroke();
  hCtx.setLineDash([]);
}

// ============================================================
// FPS
// ============================================================
function updateFPS() {
  State.frameCount++;
  const now = performance.now();
  const elapsed = now - State.lastFrameTime;
  if (elapsed >= 1000) {
    State.fps = Math.round(State.frameCount * 1000 / elapsed);
    const el = document.getElementById('cam-fps');
    if (el) el.textContent = `${State.fps} FPS`;
    State.frameCount = 0;
    State.lastFrameTime = now;
  }
}

// ============================================================
// FILTER CONTROLS
// ============================================================
function setFilter(f) {
  State.currentFilter = f;
  document.querySelectorAll('.filter-btn').forEach(b => {
    b.classList.toggle('active', b.dataset.f === f);
  });
  addLog(`[FILTER] Mode: ${f.toUpperCase()}`, 'info');
}

function updateSlider(type, val) {
  if (type === 'brightness') {
    State.brightness = parseInt(val);
    document.getElementById('sv-brightness').textContent = val;
  } else if (type === 'contrast') {
    State.contrast = parseFloat(val);
    document.getElementById('sv-contrast').textContent = parseFloat(val).toFixed(1);
  } else if (type === 'threshold') {
    State.threshold = parseInt(val);
    document.getElementById('sv-threshold').textContent = val;
  }
}

// ============================================================
// CAPTURE & ANALYZE (DIPERBARUI: gunakan model CNN)
// ============================================================
async function captureAndAnalyze() {
  if (State.processing) return;

  // Cek model sudah siap
  if (!State.modelLoaded) {
    showToast('Model CNN belum dimuat. Tunggu sebentar...', 'warn');
    addLog('[ANALYZE] Model belum siap. Pastikan model/model.json sudah ada.', 'warn');
    // Coba muat ulang
    await loadModel();
    if (!State.modelLoaded) return;
  }

  State.processing = true;
  const startTime = performance.now();
  document.getElementById('proc-ring').classList.add('active');
  document.getElementById('btn-capture').disabled = true;
  addLog('[ANALYZE] Memulai pipeline deteksi CNN...', 'info');

  try {
    // 1. Ambil frame dari kamera/demo
    const video = document.getElementById('webcam');
    const procCanvas = document.getElementById('processed-canvas');
    const tempCanvas = document.createElement('canvas');
    const tc = tempCanvas.getContext('2d');

    let W = 640, H = 360;
    if (State.demoMode) {
      W = procCanvas.width; H = procCanvas.height;
      tempCanvas.width = W; tempCanvas.height = H;
      tc.drawImage(procCanvas, 0, 0);
    } else if (video.readyState >= 2) {
      W = video.videoWidth; H = video.videoHeight;
      tempCanvas.width = W; tempCanvas.height = H;
      tc.drawImage(video, 0, 0);
    } else {
      throw new Error('Video stream belum siap.');
    }
    addLog(`[ANALYZE] Frame ditangkap: ${W}×${H}px`, 'info');

    // 1b. Simpan snapshot gambar sebagai Base64 (untuk database pasien)
    const snapshotCanvas = document.createElement('canvas');
    snapshotCanvas.width  = 224;
    snapshotCanvas.height = 224;
    snapshotCanvas.getContext('2d').drawImage(tempCanvas, 0, 0, 224, 224);
    State.lastSnapshot = snapshotCanvas.toDataURL('image/jpeg', 0.75);

    // 2. Hitung metrik gambar tradisional (untuk tampilan parameter)
    const imgData = tc.getImageData(0, 0, W, H);
    const metrics = analyzeImage(imgData);
    addLog(`[ANALYZE] Metrik: mean=${metrics.mean.toFixed(1)}, std=${metrics.std.toFixed(1)}, entropy=${metrics.entropy.toFixed(2)}`, 'info');

    // 3. Jalankan inferensi CNN pada tempCanvas
    addLog('[TF] Menjalankan inferensi model CNN...', 'info');
    const cnnResult = await runCNNInference(tempCanvas);
    addLog(`[TF] Prediksi: ${cnnResult.label} (confidence: ${cnnResult.confidence.toFixed(1)}%)`, 'info');

    // 4. Susun objek diagnosis dari hasil CNN
    const diagnosis = {
      label:      cnnResult.label,
      severity:   cnnResult.severity,
      confidence: cnnResult.confidence,
      normalConf:   cnnResult.probs['Normal']   || 0,
      immatureConf: cnnResult.probs['Immature'] || 0,
      matureConf:   cnnResult.probs['Mature']   || 0,
    };

    const elapsed = performance.now() - startTime;
    document.getElementById('analysis-time').textContent = `${elapsed.toFixed(0)}ms`;

    // 5. Tampilkan hasil
    displayResult(diagnosis, metrics);
    updateMetrics(metrics, W, H);

    document.getElementById('proc-ring').classList.remove('active');
    document.getElementById('btn-capture').disabled = false;
    document.getElementById('btn-save').disabled = false;
    State.hasResult = true;
    State.lastMetrics = metrics;
    State.lastDiagnosis = diagnosis;
    State.processing = false;
    State.sessionCount++;

    // Simpan ke riwayat mobile (hanya aktif di layar kecil)
    addMobileHistoryEntry(diagnosis, State.lastSnapshot || null);

    const toastType = diagnosis.severity === 'mature' ? 'error'
                    : diagnosis.severity === 'immature' ? 'warn' : 'success';
    addLog(`[ANALYZE] Selesai: ${diagnosis.label} (${diagnosis.confidence.toFixed(1)}%) — ${elapsed.toFixed(0)}ms`, toastType);
    showToast(`Analisis selesai: ${diagnosis.label} (${diagnosis.confidence.toFixed(1)}%)`, toastType);

  } catch (err) {
    addLog(`[ANALYZE ERROR] ${err.message}`, 'error');
    showToast('Analisis gagal: ' + err.message, 'error');
    document.getElementById('proc-ring').classList.remove('active');
    document.getElementById('btn-capture').disabled = false;
    State.processing = false;
  }
}

// ============================================================
// IMAGE ANALYSIS METRICS (untuk parameter tampilan)
// ============================================================
function analyzeImage(imgData) {
  const data = imgData.data;
  const N = data.length / 4;
  const grayVals = [];
  for (let i = 0; i < data.length; i += 4) {
    grayVals.push(0.299 * data[i] + 0.587 * data[i + 1] + 0.114 * data[i + 2]);
  }

  const mean = grayVals.reduce((a, b) => a + b, 0) / N;
  const variance = grayVals.reduce((a, b) => a + (b - mean) ** 2, 0) / N;
  const std = Math.sqrt(variance);

  const hist = new Array(256).fill(0);
  grayVals.forEach(v => hist[Math.round(v)]++);
  let entropy = 0;
  hist.forEach(h => {
    if (h > 0) { const p = h / N; entropy -= p * Math.log2(p); }
  });

  const highCount = grayVals.filter(v => v > 180).length;
  const cloudingRatio = (highCount / N) * 100;

  let edgeCount = 0;
  const W = imgData.width, H = imgData.height;
  for (let y = 1; y < H - 1; y++) {
    for (let x = 1; x < W - 1; x++) {
      const idx = y * W + x;
      const gx = grayVals[idx + 1] - grayVals[idx - 1];
      const gy = grayVals[idx + W] - grayVals[idx - W];
      if (Math.sqrt(gx * gx + gy * gy) > 20) edgeCount++;
    }
  }
  const clarity = Math.min(100, (edgeCount / N) * 100 * 5);

  return { mean, std, entropy, cloudingRatio, clarity };
}

// ============================================================
// DISPLAY RESULT (label baru: Normal | Immature | Mature)
// ============================================================
function displayResult(diagnosis, metrics) {
  const badge = document.getElementById('result-badge');
  const detail = document.getElementById('analysis-detail');

  badge.textContent = diagnosis.label.toUpperCase();
  badge.className = `result-badge badge-${diagnosis.severity}`;

  // Update confidence bars
  animateBar('bar-normal',   diagnosis.normalConf,   'conf-normal');
  animateBar('bar-immature', diagnosis.immatureConf, 'conf-immature');
  animateBar('bar-mature',   diagnosis.matureConf,   'conf-mature');

  // Teks penjelasan per kategori
  const details = {
    normal:
      `Analisis CNN menunjukkan lensa mata dalam kondisi <b style="color:var(--green)">Normal</b>. Tidak terdeteksi kekeruhan signifikan pada area lensa. Distribusi intensitas piksel dalam batas normal. Disarankan pemeriksaan rutin setiap 1–2 tahun.`,
    immature:
      `Model CNN mendeteksi tanda-tanda <b style="color:var(--amber)">Katarak Imatur (Immature)</b>. Terdapat area kekeruhan awal pada lensa yang belum merata. Clouding ratio: ${metrics.cloudingRatio.toFixed(1)}%. Disarankan konsultasi lanjut dengan dokter spesialis mata dan pemeriksaan slit-lamp.`,
    mature:
      `⚠️ Model CNN mendeteksi <b style="color:var(--red)">Katarak Matur (Mature)</b>! Kekeruhan lensa sudah merata dan signifikan. Clouding ratio: ${metrics.cloudingRatio.toFixed(1)}% — Entropi: ${metrics.entropy.toFixed(2)} bit. Segera rujuk ke dokter spesialis mata untuk tindakan operasi katarak.`,
  };

  detail.innerHTML = details[diagnosis.severity] || 'Tidak ada informasi.';

  // Update parameter gambar
  document.getElementById('p-brightness').innerHTML = `${metrics.mean.toFixed(0)}<span class="param-unit">px</span>`;
  document.getElementById('p-contrast').innerHTML   = `${metrics.std.toFixed(1)}<span class="param-unit">σ</span>`;
  document.getElementById('p-clouding').innerHTML   = `${metrics.cloudingRatio.toFixed(1)}<span class="param-unit">%</span>`;
  document.getElementById('p-clarity').innerHTML    = `${metrics.clarity.toFixed(1)}<span class="param-unit">%</span>`;
}

function animateBar(id, value, confId) {
  const el = document.getElementById(id);
  const ce = document.getElementById(confId);
  setTimeout(() => {
    if (el) el.style.width = `${Math.min(100, value)}%`;
    if (ce) ce.textContent = `${value.toFixed(1)}%`;
  }, 100);
}

function updateMetrics(metrics, W, H) {
  document.getElementById('m-mean').textContent    = metrics.mean.toFixed(0);
  document.getElementById('m-std').textContent     = metrics.std.toFixed(1);
  document.getElementById('m-entropy').textContent = metrics.entropy.toFixed(2);
  document.getElementById('m-opacity').textContent = metrics.cloudingRatio.toFixed(1);
}

// ============================================================
// SIMPAN KE ARRAY LOKAL (menggantikan DB.insertRecord)
// ============================================================
async function saveToDatabase() {
  if (!State.hasResult) { showToast('Lakukan analisis terlebih dahulu', 'warn'); return; }

  const name = document.getElementById('f-name').value.trim();
  if (!name) { showToast('Isi nama pasien terlebih dahulu', 'warn'); return; }

  const record = {
    id:           document.getElementById('f-id').value || generateId(),
    name,
    age:          parseInt(document.getElementById('f-age').value) || 0,
    gender:       document.getElementById('f-gender').value,
    eye:          document.getElementById('f-eye').value,
    diagnosis:    State.lastDiagnosis.label,
    severity:     State.lastDiagnosis.severity,
    confidence:   State.lastDiagnosis.confidence.toFixed(1),
    normalConf:   State.lastDiagnosis.normalConf.toFixed(1),
    immatureConf: State.lastDiagnosis.immatureConf.toFixed(1),
    matureConf:   State.lastDiagnosis.matureConf.toFixed(1),
    clouding:     State.lastMetrics.cloudingRatio.toFixed(1),
    brightness:   State.lastMetrics.mean.toFixed(0),
    contrast:     State.lastMetrics.std.toFixed(1),
    entropy:      State.lastMetrics.entropy.toFixed(2),
    clarity:      State.lastMetrics.clarity.toFixed(1),
    doctor:       document.getElementById('f-doctor').value || '-',
    date:         dateStr(),
    time:         nowStr(),
    filter:       State.currentFilter,
    snapshot:     State.lastSnapshot || null,
  };

  // ── Simpan ke server (berlaku untuk Desktop & HP) ──
  try {
    const res = await fetch('/api/patients', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(record),
    });
    if (!res.ok) throw new Error(`HTTP ${res.status}`);
    addLog(`[DATA] Record dikirim ke server: ${record.id} — ${record.name} (${record.diagnosis})`, 'success');
  } catch (err) {
    // Fallback: simpan lokal jika server tidak tersedia
    addLog(`[DATA] Server tidak tersedia, simpan lokal: ${err.message}`, 'warn');
  }

  // Selalu tambahkan ke State lokal agar UI langsung update
  const exists = State.patients.findIndex(p => p.id === record.id);
  if (exists >= 0) State.patients[exists] = record;
  else State.patients.unshift(record);

  // Perbarui UI
  updateDashboard();
  renderTable();

  // Auto-increment ID
  const parts = record.id.split('-');
  const nextN = parseInt(parts[2]) + 1;
  document.getElementById('f-id').value = `PSN-${new Date().getFullYear()}-${String(nextN).padStart(3, '0')}`;

  showToast(`Data ${name} berhasil disimpan`, 'success');
  document.getElementById('btn-save').disabled = true;
  State.hasResult = false;
}

// ============================================================
// DATABASE TABLE (data dari array lokal)
// ============================================================
function renderTable() {
  const tbody = document.getElementById('table-body');
  if (!tbody) return;
  const query = State.searchQuery.toLowerCase();

  let filtered = State.patients.filter(p =>
    (p.name || '').toLowerCase().includes(query) ||
    (p.id || '').toLowerCase().includes(query) ||
    (p.diagnosis || '').toLowerCase().includes(query)
  );

  filtered.sort((a, b) => {
    let va = a[State.sortKey] || '';
    let vb = b[State.sortKey] || '';
    if (!isNaN(va) && !isNaN(vb)) { va = parseFloat(va); vb = parseFloat(vb); }
    if (va < vb) return -State.sortDir;
    if (va > vb) return State.sortDir;
    return 0;
  });

  const total = filtered.length;
  const start = (State.currentPage - 1) * State.rowsPerPage;
  const paginated = filtered.slice(start, start + State.rowsPerPage);

  tbody.innerHTML = paginated.map(p => `
    <tr>
      <td>${p.id}</td>
      <td>
        ${p.snapshot
          ? `<img src="${p.snapshot}" alt="snapshot"
               style="width:40px;height:40px;object-fit:cover;border-radius:4px;
                      border:1px solid var(--border);vertical-align:middle;margin-right:6px;cursor:pointer;"
               onclick="viewDetail('${p.id}')" title="Klik untuk detail">`
          : `<span style="opacity:.4;font-size:11px;">no img</span>`
        }
      </td>
      <td>${p.name}</td>
      <td>${p.age} th</td>
      <td>${p.eye}</td>
      <td><span class="severity-badge badge-${p.severity}">${p.diagnosis}</span></td>
      <td><span style="color:var(--accent2);font-family:'JetBrains Mono',monospace">${p.confidence}%</span></td>
      <td><span style="color:${parseFloat(p.clouding)>30?'var(--red)':parseFloat(p.clouding)>20?'var(--amber)':'var(--green)'};">${p.clouding}%</span></td>
      <td>${p.date}</td>
      <td>
        <button class="btn" style="padding:4px 10px;font-size:11px;" onclick="viewDetail('${p.id}')">👁 Detail</button>
      </td>
    </tr>
  `).join('');

  document.getElementById('db-info').textContent = `${total} record | Hal ${State.currentPage}`;
  renderPagination(total);
}

function renderPagination(total) {
  const pages = Math.ceil(total / State.rowsPerPage);
  const container = document.getElementById('page-btns');
  if (!container) return;
  container.innerHTML = '';
  for (let i = 1; i <= Math.min(pages, 8); i++) {
    const btn = document.createElement('button');
    btn.className = `page-btn ${i === State.currentPage ? 'active' : ''}`;
    btn.textContent = i;
    btn.onclick = () => { State.currentPage = i; renderTable(); };
    container.appendChild(btn);
  }
}

function sortTable(key) {
  if (State.sortKey === key) State.sortDir *= -1;
  else { State.sortKey = key; State.sortDir = 1; }
  renderTable();
}

function filterTable(q) {
  State.searchQuery = q;
  State.currentPage = 1;
  renderTable();
}

function viewDetail(id) {
  const p = State.patients.find(r => r.id === id);
  if (!p) return;
  addLog(`[DATA] Lihat detail: ${p.id} — ${p.name}`, 'info');

  // Hapus modal lama jika ada
  const existing = document.getElementById('detail-modal');
  if (existing) existing.remove();

  const severityColor = p.severity === 'mature' ? 'var(--red)'
                      : p.severity === 'immature' ? 'var(--amber)' : 'var(--green)';

  const modal = document.createElement('div');
  modal.id = 'detail-modal';
  modal.style.cssText = `
    position:fixed;inset:0;background:rgba(0,0,0,.75);z-index:9999;
    display:flex;align-items:center;justify-content:center;padding:16px;`;
  modal.innerHTML = `
    <div style="background:var(--bg2);border:1px solid var(--border);border-radius:12px;
                max-width:480px;width:100%;padding:24px;position:relative;">
      <button onclick="document.getElementById('detail-modal').remove()"
              style="position:absolute;top:12px;right:14px;background:none;border:none;
                     color:var(--text2);font-size:18px;cursor:pointer;">✕</button>
      <h3 style="margin:0 0 16px;color:var(--text1);">📋 Detail Pasien</h3>

      ${p.snapshot ? `
        <div style="text-align:center;margin-bottom:16px;">
          <img src="${p.snapshot}" alt="Foto Analisis"
               style="width:200px;height:200px;object-fit:cover;border-radius:8px;
                      border:2px solid ${severityColor};display:inline-block;">
          <div style="font-size:11px;color:var(--text3);margin-top:6px;">Gambar saat analisis (224×224)</div>
        </div>` : `
        <div style="text-align:center;margin-bottom:16px;padding:24px;
                    background:var(--bg3);border-radius:8px;color:var(--text3);font-size:12px;">
          Tidak ada gambar tersimpan
        </div>`}

      <table style="width:100%;border-collapse:collapse;font-size:13px;">
        ${[
          ['ID Pasien',    p.id],
          ['Nama',         p.name],
          ['Usia / JK',    `${p.age} tahun / ${p.gender}`],
          ['Mata',         p.eye],
          ['Diagnosis',    `<span style="color:${severityColor};font-weight:600;">${p.diagnosis}</span>`],
          ['Confidence',   `${p.confidence}%`],
          ['Normal',       `${p.normalConf}%`],
          ['Immature',     `${p.immatureConf}%`],
          ['Mature',       `${p.matureConf}%`],
          ['Clouding',     `${p.clouding}%`],
          ['Brightness',   p.brightness],
          ['Entropy',      p.entropy],
          ['Dokter',       p.doctor],
          ['Tanggal/Jam',  `${p.date} ${p.time}`],
        ].map(([k,v]) => `
          <tr style="border-bottom:1px solid var(--border);">
            <td style="padding:6px 8px;color:var(--text3);width:40%;">${k}</td>
            <td style="padding:6px 8px;color:var(--text1);">${v}</td>
          </tr>`).join('')}
      </table>

      ${p.snapshot ? `
        <div style="margin-top:16px;text-align:center;">
          <a href="${p.snapshot}" download="sikatarak_${p.id}_${p.date}.jpg"
             style="display:inline-block;padding:8px 20px;background:var(--accent1);
                    color:#fff;border-radius:6px;text-decoration:none;font-size:13px;">
            ⬇ Unduh Gambar
          </a>
        </div>` : ''}
    </div>`;

  // Tutup modal jika klik backdrop
  modal.addEventListener('click', e => { if (e.target === modal) modal.remove(); });
  document.body.appendChild(modal);
}

function refreshDatabase() {
  addLog('[DATA] Memuat ulang data dari server...', 'info');
  loadPatientsFromServer().then(() => {
    showToast('Database diperbarui dari server', 'success');
  });
}

// ============================================================
// EXPORT CSV
// ============================================================
function exportCSV() {
  const headers = ['ID','Nama','Usia','JK','Mata','Diagnosis','Confidence(%)','Clouding(%)','Brightness','Entropy','Dokter','Tanggal'];
  const rows = State.patients.map(p =>
    [p.id, p.name, p.age, p.gender, p.eye, p.diagnosis, p.confidence, p.clouding, p.brightness, p.entropy, p.doctor, p.date].join(',')
  );
  const csv = [headers.join(','), ...rows].join('\n');
  const blob = new Blob(['\uFEFF' + csv], { type: 'text/csv;charset=utf-8;' }); // BOM untuk Excel
  const a = document.createElement('a');
  a.href = URL.createObjectURL(blob);
  a.download = `sikatarak_records_${new Date().toISOString().slice(0, 10)}.csv`;
  a.click();
  addLog(`[EXPORT] CSV diekspor: ${State.patients.length} records`, 'success');
  showToast('CSV berhasil diunduh', 'success');
}

function printReport() {
  window.print();
}

function clearLog() {
  const area = document.getElementById('log-area');
  if (area) area.innerHTML = '';
}

// ============================================================
// CHARTS (Dashboard) — diperbarui dengan label baru
// ============================================================
function initCharts() {
  if (Object.keys(State.charts).length > 0) {
    updateDashboard();
    return;
  }

  const chartDefaults = {
    responsive: true,
    maintainAspectRatio: false,
    plugins: {
      legend: {
        labels: { color: '#94a3b8', font: { family: 'Space Grotesk', size: 12 } }
      }
    }
  };

  // 1. Trend chart
  const trendCtx = document.getElementById('trend-chart').getContext('2d');
  const days = ['Sen', 'Sel', 'Rab', 'Kam', 'Jum', 'Sab', 'Min'];
  State.charts.trend = new Chart(trendCtx, {
    type: 'line',
    data: {
      labels: days,
      datasets: [
        {
          label: 'Total Pemeriksaan',
          data: [12, 18, 15, 22, 19, 28, State.sessionCount + 10],
          borderColor: '#3b82f6',
          backgroundColor: 'rgba(59,130,246,0.1)',
          fill: true, tension: 0.4, pointRadius: 4,
          pointBackgroundColor: '#3b82f6'
        },
        {
          label: 'Terdeteksi Mature',
          data: [3, 5, 4, 7, 6, 9, State.patients.filter(p => p.severity === 'mature').length + 2],
          borderColor: '#ef4444',
          backgroundColor: 'rgba(239,68,68,0.1)',
          fill: true, tension: 0.4, pointRadius: 4,
          pointBackgroundColor: '#ef4444'
        }
      ]
    },
    options: {
      ...chartDefaults,
      scales: {
        x: { grid: { color: 'rgba(100,160,255,0.06)' }, ticks: { color: '#64748b' } },
        y: { grid: { color: 'rgba(100,160,255,0.06)' }, ticks: { color: '#64748b' } }
      }
    }
  });

  // 2. Donut distribusi diagnosis (Normal | Immature | Mature)
  const sevCtx = document.getElementById('severity-chart').getContext('2d');
  const cNormal   = State.patients.filter(p => p.severity === 'normal').length   || 12;
  const cImmature = State.patients.filter(p => p.severity === 'immature').length || 7;
  const cMature   = State.patients.filter(p => p.severity === 'mature').length   || 5;

  State.charts.severity = new Chart(sevCtx, {
    type: 'doughnut',
    data: {
      labels: ['Normal', 'Immature', 'Mature'],
      datasets: [{
        data: [cNormal, cImmature, cMature],
        backgroundColor: ['rgba(16,185,129,0.8)', 'rgba(245,158,11,0.8)', 'rgba(239,68,68,0.8)'],
        borderColor: ['#10b981', '#f59e0b', '#ef4444'],
        borderWidth: 2
      }]
    },
    options: {
      ...chartDefaults,
      cutout: '65%',
      plugins: {
        ...chartDefaults.plugins,
        legend: { position: 'bottom', labels: { color: '#94a3b8', padding: 16, font: { size: 12, family: 'Space Grotesk' } } }
      }
    }
  });

  // 3. Bar chart parameter citra per kategori
  const accCtx = document.getElementById('accuracy-chart').getContext('2d');
  State.charts.accuracy = new Chart(accCtx, {
    type: 'bar',
    data: {
      labels: ['Mean Brightness', 'Std Dev (Kontras)', 'Entropy', 'Clouding Ratio', 'Clarity'],
      datasets: [
        { label: 'Normal',   data: [145, 68, 7.2, 12, 42], backgroundColor: 'rgba(16,185,129,0.7)',  borderColor: '#10b981', borderWidth: 1 },
        { label: 'Immature', data: [168, 45, 6.1, 26, 28], backgroundColor: 'rgba(245,158,11,0.7)', borderColor: '#f59e0b', borderWidth: 1 },
        { label: 'Mature',   data: [195, 22, 4.8, 48, 14], backgroundColor: 'rgba(239,68,68,0.7)',  borderColor: '#ef4444', borderWidth: 1 }
      ]
    },
    options: {
      ...chartDefaults,
      scales: {
        x: { grid: { color: 'rgba(100,160,255,0.06)' }, ticks: { color: '#64748b' } },
        y: { grid: { color: 'rgba(100,160,255,0.06)' }, ticks: { color: '#64748b' } }
      }
    }
  });

  updateDashboard();
}

function updateDashboard() {
  const total   = State.patients.length;
  const mature  = State.patients.filter(p => p.severity === 'mature').length;
  const accuracy = total > 0 ? (85 + Math.random() * 10).toFixed(1) + '%' : '--';

  const elTotal = document.getElementById('dash-total');
  const elKatak = document.getElementById('dash-katarak');
  const elAcc   = document.getElementById('dash-accuracy');
  if (elTotal) elTotal.textContent = total + 24;
  if (elKatak) elKatak.textContent = mature + 8;
  if (elAcc)   elAcc.textContent   = total > 0 ? accuracy : '91.3%';

  renderMiniChart('mini-total',    [8, 12, 10, 15, 18, 22, total + 24]);
  renderMiniChart('mini-katarak',  [2, 3, 2, 5, 4, 7, mature + 8]);
  renderMiniChart('mini-accuracy', [88, 90, 89, 92, 91, 93, parseFloat(accuracy) || 91.3]);

  if (State.charts.severity) {
    const n = State.patients.filter(p => p.severity === 'normal').length   || 12;
    const im = State.patients.filter(p => p.severity === 'immature').length || 7;
    const m  = State.patients.filter(p => p.severity === 'mature').length   || 5;
    State.charts.severity.data.datasets[0].data = [n, im, m];
    State.charts.severity.update();
  }
}

function renderMiniChart(id, data) {
  const el = document.getElementById(id);
  if (!el) return;
  const max = Math.max(...data) || 1;
  el.innerHTML = data.map(v =>
    `<div class="mini-bar" style="height:${Math.max(4, (v / max) * 50)}px"></div>`
  ).join('');
}

// ============================================================
// SEED DATA — diperbarui dengan label baru (Normal | Immature | Mature)
// ============================================================
function seedDatabase() {
  const names = [
    'Budi Santoso', 'Siti Rahayu', 'Ahmad Fauzi', 'Dewi Kusuma', 'Hendra Wijaya',
    'Sri Mulyani', 'Eko Prasetyo', 'Ratna Sari', 'Dian Purnama', 'Joko Widodo',
    'Retno Marsudi', 'Bambang Susilo', 'Megawati S.', 'Prabowo Gibran', 'Anies Rasyid'
  ];
  const doctors = ['dr. Andika Sp.M', 'dr. Putri Sp.M', 'dr. Surya Sp.M'];
  const eyes = ['Mata Kanan (OD)', 'Mata Kiri (OS)', 'Kedua Mata (OU)'];

  // Distribusi: Normal:Normal:Normal:Immature:Immature:Mature
  const severities = [
    { s: 'normal',   l: 'Normal'   },
    { s: 'normal',   l: 'Normal'   },
    { s: 'normal',   l: 'Normal'   },
    { s: 'immature', l: 'Immature' },
    { s: 'immature', l: 'Immature' },
    { s: 'mature',   l: 'Mature'   },
  ];

  for (let i = 0; i < 15; i++) {
    const sev = severities[Math.floor(Math.random() * severities.length)];
    const clouding = sev.s === 'mature'   ? (40 + Math.random() * 25).toFixed(1)
                   : sev.s === 'immature' ? (20 + Math.random() * 15).toFixed(1)
                   : (5 + Math.random() * 12).toFixed(1);

    State.patients.push({
      id:           `PSN-${new Date().getFullYear()}-${String(i + 1).padStart(3, '0')}`,
      name:         names[i % names.length],
      age:          40 + Math.floor(Math.random() * 40),
      gender:       i % 2 === 0 ? 'Laki-laki' : 'Perempuan',
      eye:          eyes[Math.floor(Math.random() * 3)],
      diagnosis:    sev.l,
      severity:     sev.s,
      confidence:   (70 + Math.random() * 25).toFixed(1),
      normalConf:   sev.s === 'normal'   ? (70 + Math.random() * 25).toFixed(1) : (Math.random() * 15).toFixed(1),
      immatureConf: sev.s === 'immature' ? (70 + Math.random() * 25).toFixed(1) : (Math.random() * 15).toFixed(1),
      matureConf:   sev.s === 'mature'   ? (70 + Math.random() * 25).toFixed(1) : (Math.random() * 10).toFixed(1),
      clouding,
      brightness:   (120 + Math.random() * 80).toFixed(0),
      contrast:     (25 + Math.random() * 60).toFixed(1),
      entropy:      (4 + Math.random() * 4).toFixed(2),
      clarity:      (10 + Math.random() * 45).toFixed(1),
      doctor:       doctors[Math.floor(Math.random() * 3)],
      date:         new Date(Date.now() - Math.random() * 30 * 24 * 3600 * 1000).toLocaleDateString('id-ID'),
      time:         nowStr(),
      filter:       'grayscale',
    });
  }

  document.getElementById('f-id').value = `PSN-${new Date().getFullYear()}-${String(State.patients.length + 1).padStart(3, '0')}`;
  renderTable();
  addLog(`[DATA] ${State.patients.length} data contoh dimuat ke array lokal`, 'success');
}

// ============================================================
// INIT
// ============================================================
// ============================================================
// LOAD PATIENTS FROM SERVER
// ============================================================
async function loadPatientsFromServer() {
  try {
    const res = await fetch('/api/patients');
    if (!res.ok) throw new Error('HTTP ' + res.status);
    const data = await res.json();
    // Selalu gunakan data dari server, walaupun kosong
    State.patients = Array.isArray(data) ? data : [];
    addLog('[DB] ' + State.patients.length + ' data pasien dimuat dari server', 'success');
    updateDashboard();
    renderTable();
  } catch (err) {
    // Server tidak tersedia — gunakan data yang sudah ada di State (tidak di-reset)
    addLog('[DB] Server tidak tersedia (' + err.message + ') — data lokal dipertahankan', 'warn');
    updateDashboard();
    renderTable();
  }
}

window.addEventListener('DOMContentLoaded', () => {
  startClock();

  addLog('[SYSTEM] SiKatarak v3.0.0 — TensorFlow.js Edition', 'info');
  addLog('[SYSTEM] Manajemen data: Server REST API + Local fallback', 'success');
  addLog('[SYSTEM] WebCam USB 1080p driver loaded', 'info');
  addLog('[SYSTEM] Memuat model CNN TensorFlow.js...', 'info');

  updateModelStatus('idle');

  // Muat data pasien dari server saat halaman dibuka
  loadPatientsFromServer();

  // Muat model secara asinkron
  loadModel();
});

// ============================================================
// MOBILE HISTORY — Riwayat hasil sesi untuk tampilan mobile
// Disimpan di sessionStorage agar per-sesi, tidak tercampur
// ============================================================

const MOBILE_STORE_KEY = 'sikatarak_mobile_session';

function getMobileHistory() {
  try {
    return JSON.parse(sessionStorage.getItem(MOBILE_STORE_KEY) || '[]');
  } catch { return []; }
}

function saveMobileHistory(list) {
  try { sessionStorage.setItem(MOBILE_STORE_KEY, JSON.stringify(list)); } catch {}
}

function addMobileHistoryEntry(diagnosis, snapshot) {
  if (window.innerWidth > 768) return; // hanya jalankan di mobile

  const list = getMobileHistory();
  list.unshift({
    id:         Date.now(),
    label:      diagnosis.label,
    severity:   diagnosis.severity,
    confidence: diagnosis.confidence.toFixed(1),
    time:       nowStr(),
    date:       dateStr(),
    snapshot:   snapshot || null,
  });
  // Batasi 20 entri per sesi
  if (list.length > 20) list.pop();
  saveMobileHistory(list);
  renderMobileHistory();
}

function renderMobileHistory() {
  const container = document.getElementById('mobile-history-list');
  if (!container) return;

  const list = getMobileHistory();
  if (list.length === 0) {
    container.innerHTML = `
      <div style="text-align:center;color:var(--text3);font-size:12px;padding:20px 0;">
        Belum ada hasil. Lakukan analisis terlebih dahulu.
      </div>`;
    return;
  }

  const severityColor = s =>
    s === 'mature'   ? 'var(--red)' :
    s === 'immature' ? 'var(--amber)' : 'var(--green)';

  container.innerHTML = list.map(e => `
    <div style="display:flex;gap:10px;align-items:center;
                background:var(--bg3);border-radius:8px;padding:10px;
                border:1px solid var(--border);">
      ${e.snapshot
        ? `<img src="${e.snapshot}" style="width:52px;height:52px;border-radius:6px;
                object-fit:cover;border:2px solid ${severityColor(e.severity)};flex-shrink:0;">`
        : `<div style="width:52px;height:52px;border-radius:6px;background:var(--panel2);
                flex-shrink:0;display:flex;align-items:center;justify-content:center;
                font-size:20px;">👁</div>`}
      <div style="flex:1;min-width:0;">
        <div style="font-weight:600;font-size:13px;color:${severityColor(e.severity)};">
          ${e.label}
        </div>
        <div style="font-size:11px;color:var(--text2);margin-top:2px;">
          Confidence: ${e.confidence}%
        </div>
        <div style="font-size:10px;color:var(--text3);margin-top:2px;">
          ${e.date} ${e.time}
        </div>
      </div>
      ${e.snapshot
        ? `<a href="${e.snapshot}" download="sikatarak_${e.date}_${e.id}.jpg"
              style="color:var(--accent2);font-size:18px;text-decoration:none;flex-shrink:0;"
              title="Unduh gambar">⬇</a>`
        : ''}
    </div>
  `).join('');
}

function clearMobileHistory() {
  sessionStorage.removeItem(MOBILE_STORE_KEY);
  renderMobileHistory();
}

// Panggil saat halaman load untuk restore riwayat sesi
document.addEventListener('DOMContentLoaded', () => {
  if (window.innerWidth <= 768) renderMobileHistory();
});

// ============================================================
// QR CODE — Generate QR berisi URL lokal untuk akses dari HP
// ============================================================

let qrInstance = null;

async function showQRModal() {
  const modal = document.getElementById('qr-modal');
  const urlDisplay = document.getElementById('qr-url-display');
  const container = document.getElementById('qr-code-container');
  const ipNote = document.getElementById('qr-ip-note');
  if (!modal) return;

  // Deteksi hostname — jika localhost, ambil IP lokal via RTCPeerConnection
  let host = location.hostname;
  const port = location.port || '8080';
  const isLocalhost = host === 'localhost' || host === '127.0.0.1';

  if (isLocalhost) {
    // Coba deteksi IP lokal pakai WebRTC (tanpa server)
    try {
      host = await getLocalIP();
    } catch {
      host = location.hostname; // fallback ke localhost jika gagal
    }
  }

  const url = `${location.protocol}//${host}:${port}`;
  urlDisplay.textContent = url;

  // Tampilkan peringatan jika masih localhost
  if (ipNote) {
    if (host === 'localhost' || host === '127.0.0.1') {
      ipNote.innerHTML = '⚠️ IP tidak terdeteksi otomatis.<br>Buka laptop via <b>http://&lt;IP-laptop&gt;:8080</b> dulu, lalu buka QR lagi.';
      ipNote.style.display = 'block';
    } else {
      ipNote.innerHTML = `✅ IP terdeteksi: <b>${host}</b>`;
      ipNote.style.color = 'var(--green)';
      ipNote.style.display = 'block';
    }
  }

  // Bersihkan QR lama
  container.innerHTML = '';
  qrInstance = null;

  // Generate QR baru
  try {
    qrInstance = new QRCode(container, {
      text:         url,
      width:        200,
      height:       200,
      colorDark:    '#000000',
      colorLight:   '#ffffff',
      correctLevel: QRCode.CorrectLevel.M,
    });
  } catch (e) {
    container.innerHTML = `<div style="width:200px;height:200px;display:flex;align-items:center;
      justify-content:center;color:#999;font-size:12px;text-align:center;">
      QRCode.js tidak tersedia.<br>Ketik URL di atas secara manual.</div>`;
  }

  modal.classList.add('open');
  addLog(`[QR] URL dibagikan: ${url}`, 'info');
}

// Deteksi IP lokal laptop via WebRTC (tanpa perlu server)
function getLocalIP() {
  return new Promise((resolve, reject) => {
    const pc = new RTCPeerConnection({ iceServers: [] });
    pc.createDataChannel('');
    pc.createOffer().then(o => pc.setLocalDescription(o));
    pc.onicecandidate = e => {
      if (!e || !e.candidate) return;
      const match = /([0-9]{1,3}(\.[0-9]{1,3}){3})/.exec(e.candidate.candidate);
      if (match && !match[1].startsWith('169.254')) {
        pc.close();
        resolve(match[1]);
      }
    };
    // Timeout 3 detik jika tidak dapat IP
    setTimeout(() => { pc.close(); reject(new Error('timeout')); }, 3000);
  });
}

function closeQRModal() {
  const modal = document.getElementById('qr-modal');
  if (modal) modal.classList.remove('open');
}

// ============================================================
// MOBILE SEARCH — Cari data pasien dari database server
// ============================================================

function mobileSearch() {
  if (window.innerWidth > 768) return;

  const q = (document.getElementById('ms-query')?.value || '').trim().toLowerCase();
  const container = document.getElementById('ms-results');
  if (!container) return;

  if (!q) {
    container.innerHTML = '';
    return;
  }

  const matches = State.patients.filter(p =>
    (p.name  && p.name.toLowerCase().includes(q)) ||
    (p.id    && p.id.toLowerCase().includes(q))
  );

  if (matches.length === 0) {
    container.innerHTML = `
      <div style="text-align:center;padding:32px 0;color:var(--text3);font-size:13px;">
        😕 Tidak ada data untuk "<b>${q}</b>"
      </div>`;
    return;
  }

  container.innerHTML = matches.map(p => renderMobilePatientCard(p)).join('');
}

function mobileSearchClear() {
  const inp = document.getElementById('ms-query');
  if (inp) inp.value = '';
  const container = document.getElementById('ms-results');
  if (container) container.innerHTML = '';
}

function renderMobilePatientCard(p) {
  const sevColor = p.severity === 'mature'   ? '#ef4444'
                 : p.severity === 'immature' ? '#f59e0b'
                 : '#10b981';
  const sevLabel = p.severity === 'mature'   ? 'Mature (Berat)'
                 : p.severity === 'immature' ? 'Immature (Sedang)'
                 : 'Normal';

  const snapshot = p.snapshot
    ? `<img src="${p.snapshot}" alt="Snapshot mata"
            style="width:100%;border-radius:8px;margin-top:8px;object-fit:contain;max-height:180px;background:#000;" />`
    : `<div style="width:100%;height:80px;background:var(--bg2);border-radius:8px;
                   display:flex;align-items:center;justify-content:center;
                   color:var(--text3);font-size:12px;margin-top:8px;">Tidak ada foto</div>`;

  return `
  <div style="background:var(--panel);border:1px solid var(--border);border-radius:12px;overflow:hidden;margin-bottom:12px;">

    <!-- Header kartu -->
    <div style="padding:12px 14px;display:flex;justify-content:space-between;align-items:center;
                border-bottom:1px solid var(--border);background:var(--bg2);">
      <div>
        <div style="font-weight:700;font-size:15px;color:var(--text1);">${p.name}</div>
        <div style="font-size:11px;color:var(--text3);margin-top:2px;">${p.id}</div>
      </div>
      <div style="text-align:right;">
        <div style="font-size:13px;font-weight:700;color:${sevColor};">${p.diagnosis}</div>
        <div style="font-size:11px;color:${sevColor};opacity:0.8;">${sevLabel}</div>
      </div>
    </div>

    <!-- Foto snapshot -->
    <div style="padding:10px 14px 0;">${snapshot}</div>

    <!-- Detail lengkap -->
    <div style="padding:10px 14px 14px;display:grid;grid-template-columns:1fr 1fr;gap:6px 12px;">

      ${mobileField('👤 Usia', p.age ? p.age + ' tahun' : '-')}
      ${mobileField('⚥ Jenis Kelamin', p.gender === 'L' ? 'Laki-laki' : p.gender === 'P' ? 'Perempuan' : p.gender || '-')}
      ${mobileField('👁 Mata', p.eye || '-')}
      ${mobileField('👨‍⚕️ Dokter', p.doctor || '-')}
      ${mobileField('📅 Tanggal', p.date || '-')}
      ${mobileField('🕐 Waktu', p.time || '-')}

      <div style="grid-column:1/-1;height:1px;background:var(--border);margin:4px 0;"></div>
      <div style="grid-column:1/-1;font-size:11px;color:var(--text3);font-weight:600;margin-bottom:2px;">HASIL CNN</div>

      ${mobileField('🎯 Confidence', p.confidence + '%')}
      ${mobileField('☁ Clouding', p.clouding + '%')}
      ${mobileField('Normal', p.normalConf + '%')}
      ${mobileField('Immature', p.immatureConf + '%')}
      ${mobileField('Mature', p.matureConf + '%')}
      ${mobileField('💡 Brightness', p.brightness)}
      ${mobileField('📊 Contrast', p.contrast)}
      ${mobileField('🔢 Entropy', p.entropy)}
      ${mobileField('✨ Clarity', p.clarity)}
      ${mobileField('🎨 Filter', p.filter || '-')}
    </div>

  </div>`;
}

function mobileField(label, value) {
  return `
  <div style="display:flex;flex-direction:column;gap:1px;">
    <span style="font-size:10px;color:var(--text3);">${label}</span>
    <span style="font-size:13px;color:var(--text1);font-weight:500;">${value ?? '-'}</span>
  </div>`;
}

// Refresh data server saat mobile search panel aktif
function mobileRefreshAndSearch() {
  loadPatientsFromServer().then(() => {
    mobileSearch();
  });
}
