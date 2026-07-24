/**
 * Content script untuk YouTube Content Censorer
 * Mendeteksi thumbnail gambar dan judul video, mengirim ke backend untuk klasifikasi,
 * dan blur jika terdeteksi vulgar.
 *
 * Mendukung 2 mode sensor:
 *  - "blur"  : konten di-blur, hover untuk melihat (Blur / Hover to Reveal)
 *  - "block" : konten tersembunyi total, link tidak bisa diklik (Full Block)
 */

const API_BASE = "http://localhost:5000";

// Permanent censor styling
const CENSOR_CLASS = "yc-censored";
const CENSOR_LABEL_CLASS = "yc-censor-label";

// Preview video processing cache
let processedVideoElements = new Set();

// State
let isEnabled = true;
let censorMode = "block"; // "blur" atau "block"
let processedElements = new Set();

// Cross-modal per-card state (if either image or text is vulgar => blur BOTH)
const cardState = new WeakMap();

/**
 * Inject / re-inject CSS based on current censorMode.
 * Called on init and every time the mode changes.
 */
function ensureCensorStyleInjected() {
  // Always remove the old style to re-inject with correct mode rules
  const existing = document.getElementById("yc-censor-style");
  if (existing) existing.remove();

  const style = document.createElement("style");
  style.id = "yc-censor-style";

  if (censorMode === "blur") {
    // ── Mode BLUR: hover to reveal ──────────────────────────────
    style.textContent = `
      /* Default: blurred */
      .${CENSOR_CLASS} {
        filter: blur(40px) !important;
        transition: filter 0.3s ease !important;
      }

      /* On hover: reveal (remove blur) */
      .${CENSOR_CLASS}:hover {
        filter: none !important;
      }

      /* Keep subtree blurred by default, revealed on hover */
      .${CENSOR_CLASS} * {
        filter: blur(40px) !important;
        transition: filter 0.3s ease !important;
      }
      .${CENSOR_CLASS}:hover * {
        filter: none !important;
      }

      /* Label */
      .${CENSOR_CLASS} .${CENSOR_LABEL_CLASS} {
        position: absolute;
        top: 50%;
        left: 50%;
        transform: translate(-50%, -50%);
        background: rgba(0, 0, 0, 0.7);
        color: white;
        padding: 8px 12px;
        border-radius: 4px;
        font-size: 12px;
        font-weight: bold;
        pointer-events: none;
        z-index: 2147483647;
        filter: none !important;
        transition: opacity 0.3s ease !important;
      }
      /* Hide label when hovering (content is visible) */
      .${CENSOR_CLASS}:hover .${CENSOR_LABEL_CLASS} {
        opacity: 0 !important;
        filter: none !important;
      }
    `;
  } else {
    // ── Mode BLOCK: full block (default, sama seperti sebelumnya) ──
    style.textContent = `
      /* Base permanent blur */
      .${CENSOR_CLASS} {
        filter: blur(40px) !important;
        pointer-events: none !important;
      }

      /* Some YouTube hover effects re-apply transforms/filters; enforce again */
      .${CENSOR_CLASS}:hover,
      .${CENSOR_CLASS}:focus,
      .${CENSOR_CLASS}:active {
        filter: blur(40px) !important;
      }

      /* 
        YouTube sometimes applies filter/transform on child nodes (or swaps nodes on hover),
        causing a brief unblur. Force blur on the entire subtree too.
      */
      .${CENSOR_CLASS} *,
      .${CENSOR_CLASS}:hover *,
      .${CENSOR_CLASS}:focus *,
      .${CENSOR_CLASS}:active * {
        filter: blur(40px) !important;
        pointer-events: none !important;
      }

      /* Special-case: global hover preview overlay */
      #video-preview.${CENSOR_CLASS},
      #video-preview.${CENSOR_CLASS} *,
      #video-preview.${CENSOR_CLASS}:hover,
      #video-preview.${CENSOR_CLASS}:hover * {
        filter: blur(40px) !important;
        pointer-events: none !important;
      }

      /*
       * INSTANT hover-preview kill via CSS.
       * When user hovers a censored card, body gets class 'yc-hovering-censored'.
       * This CSS rule fires INSTANTLY (no JS delay), hiding the preview overlay
       * before any video frame can render.
       */
      body.yc-hovering-censored #video-preview,
      body.yc-hovering-censored ytd-video-preview,
      body.yc-hovering-censored #video-preview *,
      body.yc-hovering-censored ytd-video-preview * {
        opacity: 0 !important;
        visibility: hidden !important;
        pointer-events: none !important;
      }

      .${CENSOR_CLASS} .${CENSOR_LABEL_CLASS} {
        position: absolute;
        top: 50%;
        left: 50%;
        transform: translate(-50%, -50%);
        background: rgba(0, 0, 0, 0.7);
        color: white;
        padding: 8px 12px;
        border-radius: 4px;
        font-size: 12px;
        font-weight: bold;
        pointer-events: none;
        z-index: 2147483647;
        filter: none !important; /* keep label readable */
      }

      /* Ensure label itself does not get blurred by the subtree blur rules */
      .${CENSOR_CLASS} .${CENSOR_LABEL_CLASS},
      .${CENSOR_CLASS}:hover .${CENSOR_LABEL_CLASS},
      .${CENSOR_CLASS}:focus .${CENSOR_LABEL_CLASS},
      .${CENSOR_CLASS}:active .${CENSOR_LABEL_CLASS} {
        filter: none !important;
        pointer-events: none !important;
      }
    `;
  }

  document.documentElement.appendChild(style);
}

function getOrInitCardState(card) {
  let s = cardState.get(card);
  if (!s) {
    s = {
      imageChecked: false,
      textChecked: false,
      imageVulgar: false,
      textVulgar: false,
      censoredApplied: false,
      // Keep last known elements
      titleEl: null,
      thumbEl: null,
    };
    cardState.set(card, s);
  }
  return s;
}

function findTitleElement(card) {
  if (!card?.querySelector) return null;
  return card.querySelector("#video-title") || card.querySelector("a#video-title") || null;
}

function findThumbnailContainer(card) {
  if (!card) return null;
  // prefer stable thumbnail container
  return (
    card.querySelector?.("ytd-thumbnail") ||
    card.querySelector?.("a#thumbnail") ||
    card.querySelector?.("#thumbnail") ||
    null
  );
}

function applyCensorToCard(card, reason = "") {
  if (!card) return;
  const s = getOrInitCardState(card);
  if (s.censoredApplied) return;

  const titleEl = s.titleEl || findTitleElement(card);
  const thumbEl = s.thumbEl || findThumbnailContainer(card);

  if (thumbEl) blurElement(thumbEl);
  if (titleEl) blurElement(titleEl);

  // Block navigation/clicks only in "block" mode
  if (censorMode === "block") {
    blockCardNavigation(card);
  }

  s.censoredApplied = true;

  if (reason) {
    console.log("🔞 Censoring card (cross-modal):", reason, "| mode:", censorMode);
  }
}

// ============================================================================
// Utility Functions
// ============================================================================

/**
 * Convert image element atau canvas ke base64
 */
async function imageToBase64(imageUrl) {
  try {
    const response = await fetch(imageUrl);
    const blob = await response.blob();
    return new Promise((resolve, reject) => {
      const reader = new FileReader();
      // Ambil hanya bagian base64-nya saja (setelah koma)
      reader.onloadend = () => {
        const base64data = reader.result.split(',')[1];
        resolve(base64data);
      };
      reader.onerror = reject;
      reader.readAsDataURL(blob);
    });
  } catch (error) {
    console.error("Gagal fetch gambar:", error);
    return null;
  }
}
/**
 * Call backend untuk klasifikasi image
 */
async function classifyImage(base64Image) {
  try {
    const response = await fetch(`${API_BASE}/classify-image`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ image: base64Image })
    });
    const data = await response.json();
    return data;
  } catch (e) {
    console.error("Failed to classify image:", e);
    return { error: e.message };
  }
}

/**
 * Call backend untuk klasifikasi text
 */
async function classifyText(text) {
  try {
    const response = await fetch(`${API_BASE}/classify-text`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ text: text })
    });
    const data = await response.json();
    return data;
  } catch (e) {
    console.error("Failed to classify text:", e);
    return { error: e.message };
  }
}

/**
 * Stop a video element (preview/player) so it doesn't keep playing under blur.
 */
function stopVideoPlayback(videoEl) {
  try {
    if (!videoEl) return;
    videoEl.muted = true;
    videoEl.pause?.();
    // prevent autoplay restarting
    videoEl.autoplay = false;
    videoEl.loop = false;
    videoEl.removeAttribute("autoplay");
    videoEl.removeAttribute("loop");
  } catch {
    // ignore
  }
}

/**
 * When an element is marked censored, aggressively prevent any <video> inside from playing.
 * This helps with YouTube preview overlay, where pause() alone can be overridden.
 */
function armAntiPlayForVideosUnder(rootEl) {
  try {
    if (!rootEl?.querySelectorAll) return;
    rootEl.querySelectorAll("video").forEach((v) => {
      if (v.dataset.ycAntiPlayArmed) return;
      v.dataset.ycAntiPlayArmed = "true";

      const kill = () => stopVideoPlayback(v);
      // Try to stop whenever YouTube attempts to start/resume
      v.addEventListener("play", kill, true);
      v.addEventListener("playing", kill, true);
      v.addEventListener("timeupdate", kill, true);
    });
  } catch {
    // ignore
  }
}

/**
 * Blur element dengan style CSS
 */
function blurElement(element) {
  if (!element) return;

  ensureCensorStyleInjected();

  // Only start watchdog in block mode (blur mode allows hover reveal)
  if (censorMode === "block") {
    startCensoredVideoWatchdog();
  }

  // Prevent duplicate processing
  element.dataset.censoredByExtension = "true";
  element.classList.add(CENSOR_CLASS);

  // In block mode, stop any video(s) inside the censored element (hover preview)
  if (censorMode === "block") {
    element.querySelectorAll?.("video").forEach((v) => stopVideoPlayback(v));
    armAntiPlayForVideosUnder(element);
  }

  // Ensure overlay label exists only once
  if (!element.querySelector(`.${CENSOR_LABEL_CLASS}`)) {
    const label = document.createElement("div");
    label.className = CENSOR_LABEL_CLASS;
    label.textContent = censorMode === "block" ? "🔞 Censored" : "🔍 Hover to Reveal";

    // Use relative positioning for label overlay
    const pos = getComputedStyle(element).position;
    if (pos === "static" || !pos) {
      element.style.position = "relative";
    }

    element.appendChild(label);
  }
}

/**
 * Ambil URL gambar yang paling akurat dari elemen <img>
 * - YouTube sering pakai lazy-load: currentSrc/srcset
 */
function getBestImageUrl(img) {
  if (!img) return "";
  return img.currentSrc || img.src || "";
}

/**
 * Cari container yang paling stabil untuk di-blur (bukan hanya <img>)
 */
function getCensorTargetFromImage(img) {
  if (!img) return null;
  return (
    img.closest("ytd-thumbnail") ||
    img.closest("a#thumbnail") ||
    img.closest("a") ||
    img.parentElement ||
    img
  );
}

/**
 * Process thumbnail image dari YouTube
 */
async function processThumbnail(img) {
  if (!isEnabled || processedElements.has(img) || img.dataset.censoredByExtension) return;

  // Try to associate with a card
  const card = img.closest(
    "ytd-video-renderer, ytd-grid-video-renderer, ytd-rich-item-renderer, ytd-compact-video-renderer, ytd-playlist-video-renderer, ytd-reel-item-renderer, ytd-reel-video-renderer, ytd-rich-grid-media, ytd-rich-grid-slim-media"
  );
  const state = card ? getOrInitCardState(card) : null;

  // Ambil URL terbaik
  const url = getBestImageUrl(img);

  // Pastikan URL dari ytimg (untuk menghindari icon/avatar kecil yang bukan thumbnail)
  if (!url || !url.includes("ytimg.com")) {
    // Jika masih lazy-loading, coba ulang saat load
    img.addEventListener(
      "load",
      () => {
        const u = getBestImageUrl(img);
        if (u && u.includes("ytimg.com")) processThumbnail(img);
      },
      { once: true }
    );
    return;
  }

  // Set thumbEl ONLY for actual thumbnails (ytimg.com), not avatars/icons
  if (state) state.thumbEl = getCensorTargetFromImage(img);

  processedElements.add(img);

  try {
    if (img.offsetWidth < 50 || img.offsetHeight < 50 || img.style.display === "none") return;

    const base64 = await imageToBase64(url);
    if (!base64) return;

    const result = await classifyImage(base64);

    if (state) {
      state.imageChecked = true;
      state.imageVulgar = result.label === "vulgar";
      if (state.imageVulgar) {
        // If one is vulgar => censor both
        applyCensorToCard(card, "image");
        return;
      }
      // If text already vulgar => censor both
      if (state.textVulgar) {
        applyCensorToCard(card, "text(already vulgar)");
        return;
      }
    } else {
      // Fallback: original behavior
      if (result.label === "vulgar") {
        console.log("🔞 Censoring image:", url, "conf=", result.confidence);
        blurElement(getCensorTargetFromImage(img));
      }
    }
  } catch (e) {
    console.error("Error processing thumbnail:", e);
  }
}

/**
 * Process judul video (title)
 */
async function processTitle(titleElement) {
  if (!isEnabled || processedElements.has(titleElement) || titleElement.dataset.censoredByExtension) {
    return;
  }

  processedElements.add(titleElement);

  // Try to associate with a card
  const card = titleElement.closest(
    "ytd-video-renderer, ytd-grid-video-renderer, ytd-rich-item-renderer, ytd-compact-video-renderer, ytd-playlist-video-renderer, ytd-reel-item-renderer, ytd-reel-video-renderer, ytd-rich-grid-media, ytd-rich-grid-slim-media"
  );
  const state = card ? getOrInitCardState(card) : null;
  if (state) state.titleEl = titleElement;

  const text = titleElement.textContent.trim();
  if (!text) return;

  try {
    const result = await classifyText(text);

    if (state) {
      state.textChecked = true;
      state.textVulgar = result.label === "vulgar";
      if (state.textVulgar) {
        // If one is vulgar => censor both
        applyCensorToCard(card, "text");
        return;
      }
      // If image already vulgar => censor both
      if (state.imageVulgar) {
        applyCensorToCard(card, "image(already vulgar)");
        return;
      }
    } else {
      // Fallback: previous behavior
      if (result.label === "vulgar") {
        console.log("Censoring title (vulgar):", text);
        blurElement(titleElement);
      }
    }
  } catch (e) {
    console.error("Error processing title:", e);
  }
}

/**
 * Capture current frame from a <video> element into base64 (JPEG)
 */
function videoFrameToBase64(videoEl, maxSize = 224, quality = 0.9) {
  try {
    if (!videoEl || videoEl.readyState < 2) return null; // HAVE_CURRENT_DATA

    const vw = videoEl.videoWidth;
    const vh = videoEl.videoHeight;
    if (!vw || !vh) return null;

    const scale = Math.min(maxSize / vw, maxSize / vh, 1);
    const w = Math.max(1, Math.round(vw * scale));
    const h = Math.max(1, Math.round(vh * scale));

    const canvas = document.createElement("canvas");
    canvas.width = w;
    canvas.height = h;

    const ctx = canvas.getContext("2d", { willReadFrequently: true });
    ctx.drawImage(videoEl, 0, 0, w, h);

    const dataUrl = canvas.toDataURL("image/jpeg", quality);
    return dataUrl.split(",")[1];
  } catch (e) {
    console.error("Failed to capture video frame:", e);
    return null;
  }
}

/**
 * Find best target to blur from a preview <video>
 */
function getCensorTargetFromVideo(videoEl) {
  if (!videoEl) return null;

  // Prefer the global overlay host (stable)
  const previewRoot = videoEl.closest("#video-preview");
  if (previewRoot) return previewRoot;

  // YouTube hover preview overlay (outside of normal cards)
  const previewOverlay =
    videoEl.closest("ytd-video-preview") ||
    videoEl.closest("ytd-video-preview-loader") ||
    videoEl.closest("#video-preview-container") ||
    videoEl.closest("#player-container-wrapper") ||
    videoEl.closest("#player-container");

  return (
    previewOverlay ||
    videoEl.closest("ytd-thumbnail") ||
    videoEl.closest("a#thumbnail") ||
    videoEl.closest("ytd-rich-item-renderer") ||
    videoEl.closest("ytd-video-renderer") ||
    videoEl.parentElement ||
    videoEl
  );
}

/**
 * Process hover-preview video inside thumbnails
 */
async function processPreviewVideo(videoEl) {
  if (!isEnabled || !videoEl || processedVideoElements.has(videoEl) || videoEl.dataset.censoredByExtension) return;

  processedVideoElements.add(videoEl);

  const base64 = videoFrameToBase64(videoEl);
  if (!base64) {
    // Try again when data is ready
    const onReady = () => {
      videoEl.removeEventListener("loadeddata", onReady);
      videoEl.removeEventListener("canplay", onReady);
      processPreviewVideo(videoEl);
    };
    videoEl.addEventListener("loadeddata", onReady, { once: true });
    videoEl.addEventListener("canplay", onReady, { once: true });
    return;
  }

  try {
    const result = await classifyImage(base64);
    if (result.label === "vulgar") {
      console.log("🔞 Censoring preview video:", "conf=", result.confidence);
      // Stop playback immediately (both modes stop preview video)
      stopVideoPlayback(videoEl);
      blurElement(getCensorTargetFromVideo(videoEl));
    }
  } catch (e) {
    console.error("Error processing preview video:", e);
  }
}

// ============================================================================
// YouTube Video Card Detection
// ============================================================================

/**
 * Deteksi video card container di YouTube dan proses thumbnail + title
 */
function processVideoCard(card) {
  if (!card) return;

  // Track as processed at card-level, but still allow child processing
  const state = getOrInitCardState(card);

  // If already censored, ensure both elements are blurred (in case DOM swapped)
  if (state.censoredApplied) {
    applyCensorToCard(card, "re-apply");
    // Also keep click blocking armed (only in block mode)
    if (censorMode === "block") {
      blockCardNavigation(card);
    }
  }

  // Proses semua img di dalam card
  card.querySelectorAll("img").forEach((img) => processThumbnail(img));

  // Proses preview video jika ada (video muncul saat hover pada thumbnail)
  card.querySelectorAll("video").forEach((v) => processPreviewVideo(v));

  // Title (biasanya di dalam <a> atau <h3>)
  const titleLink = findTitleElement(card);
  if (titleLink && titleLink.textContent.trim()) {
    processTitle(titleLink);
  }
}

// ============================================================================
// Intersection Observer (Sangat Ringan & Cepat)
// ============================================================================

const viewObserver = new IntersectionObserver((entries, observer) => {
  entries.forEach(entry => {
    // Jika elemen masuk ke dalam area layar
    if (entry.isIntersecting) {
      const card = entry.target;
      processVideoCard(card);
      // Berhenti mengamati elemen ini agar tidak diproses berulang-ulang
      observer.unobserve(card);
    }
  });
}, {
  // Mulai memproses saat elemen masih berjarak 300px sebelum masuk ke layar utama 
  // agar tidak ada lag saat di-scroll
  rootMargin: "300px"
});

/**
 * Scan halaman untuk video cards dan proses
 */
function scanAndProcessVideos() {
  if (!isEnabled) return;

  // Lebih luas agar jalan di banyak halaman (home/search/watch/shorts/channel)
  const selectors = [
    "ytd-video-renderer",
    "ytd-grid-video-renderer",
    "ytd-rich-item-renderer",
    "ytd-compact-video-renderer",
    "ytd-playlist-video-renderer",
    "ytd-reel-item-renderer",
    "ytd-reel-video-renderer",
    "ytd-rich-grid-media",
    "ytd-rich-grid-slim-media",
    "ytd-structured-description-content-renderer",
    "ytd-vertical-list-renderer",
    "ytd-item-section-renderer",
    // fallback: thumbnail blocks
    "ytd-thumbnail",
    "a#thumbnail",
    // hover preview overlay host (video muncul di luar card saat hover)
    "#video-preview",
    "ytd-video-preview",
    "ytd-video-preview-loader",
  ];

  selectors.forEach((selector) => {
    document.querySelectorAll(selector).forEach((card) => {
      if (!card.dataset.isObserved) {
        card.dataset.isObserved = "true";
        viewObserver.observe(card);
      }
    });
  });

  // Also attach hover blocker for preview videos (only in block mode)
  if (censorMode === "block") {
    attachHoverPreviewBlocker(document);
  }
}

// ============================================================================
// Mutation Observer
// ============================================================================

/**
 * Observer untuk deteksi dynamic content (infinite scroll, dll)
 */
const observer = new MutationObserver((mutations) => {
  if (!isEnabled) return;

  let hasNewContent = false;
  for (let mutation of mutations) {
    if (mutation.addedNodes.length > 0) {
      hasNewContent = true;
      break; // Cukup tahu ada elemen baru, langsung keluar dari loop
    }
  }

  if (hasNewContent) {
    // Tidak perlu setTimeout yang lama, langsung daftarkan elemen baru ke observer
    scanAndProcessVideos();
  }
});

// ============================================================================
// Init
// ============================================================================

function initializeObserver() {
  observer.observe(document.body, {
    childList: true,
    subtree: true,
    attributes: false,
    characterData: false
  });
}

/**
 * Track the currently hovered video card globally.
 * Uses a CSS body class for INSTANT preview hiding (no JS timing gap).
 */
function setupGlobalHoverTracker() {
  const CARD_SELECTORS = "ytd-video-renderer, ytd-grid-video-renderer, ytd-rich-item-renderer, ytd-compact-video-renderer, ytd-playlist-video-renderer, ytd-reel-item-renderer, ytd-reel-video-renderer, ytd-rich-grid-media, ytd-rich-grid-slim-media, ytd-thumbnail, a#thumbnail";

  document.addEventListener("mouseover", (e) => {
    if (!isEnabled) return;
    const target = e.target;
    if (!target) return;

    const card = target.closest?.(CARD_SELECTORS);

    if (card) {
      currentlyHoveredCard = card;

      // If the card is censored → add body class so CSS instantly hides preview
      const isCensored = card.classList.contains(CENSOR_CLASS) || card.querySelector?.(`.${CENSOR_CLASS}`);
      if (censorMode === "block" && isCensored) {
        document.body.classList.add("yc-hovering-censored");
        // Also stop any preview videos via JS as backup
        const previewHost = document.querySelector("#video-preview, ytd-video-preview");
        if (previewHost) {
          previewHost.querySelectorAll("video").forEach((v) => stopVideoPlayback(v));
        }
      } else {
        document.body.classList.remove("yc-hovering-censored");
      }
    } else {
      currentlyHoveredCard = null;
      document.body.classList.remove("yc-hovering-censored");
    }
  }, true);
}

/**
 * Handle HTML5 video playing to prevent play inside blocked cards or during censored hovers.
 */
function setupGlobalVideoPlayInterceptor() {
  const handlePlay = (e) => {
    if (!isEnabled || censorMode !== "block") return;
    const video = e.target;
    if (!video) return;

    // Check if the video is inside a censored container
    if (video.closest(`.${CENSOR_CLASS}`)) {
      stopVideoPlayback(video);
      e.preventDefault();
      e.stopPropagation();
      return;
    }

    // Check if the body has the hovering-censored class (user is hovering a censored card)
    if (document.body.classList.contains("yc-hovering-censored")) {
      const previewHost = video.closest("#video-preview, ytd-video-preview");
      if (previewHost) {
        stopVideoPlayback(video);
        e.preventDefault();
        e.stopPropagation();
      }
    }
  };

  document.addEventListener("play", handlePlay, true);
  document.addEventListener("playing", handlePlay, true);
}

/**
 * Start extension
 */
function start() {
  console.log("YouTube Content Censorer: Starting...");

  // Set up global mouse & video listeners early (before storage callback)
  // These must be active immediately so CSS body class is toggled on first hover
  setupGlobalHoverTracker();
  setupGlobalVideoPlayInterceptor();

  // Load censor mode from storage before starting
  chrome.storage.local.get(["censorMode"], (items) => {
    censorMode = items.censorMode || "block";
    console.log("YouTube Content Censorer: Mode =", censorMode);

    // Inject CSS for the current mode
    ensureCensorStyleInjected();

    // Initial scan
    scanAndProcessVideos();

    // Setup observer untuk dynamic content
    initializeObserver();

    // Attach hover blocker early (only in block mode)
    if (censorMode === "block") {
      attachHoverPreviewBlocker(document);

      // Strong global lock for hover preview overlay
      startHoverPreviewGlobalLock();

      // Final safety: block any navigation triggered globally
      startGlobalNavigationBlocker();
    }

    console.log("YouTube Content Censorer: Ready!");
  });
}

/**
 * While a censored element is on screen, YouTube may recreate/replace preview <video> nodes.
 * This watchdog periodically pauses any video inside censored containers.
 * Only active in "block" mode.
 */
function startCensoredVideoWatchdog() {
  if (window.__ycCensoredWatchdogStarted) return;
  window.__ycCensoredWatchdogStarted = true;

  setInterval(() => {
    if (!isEnabled || censorMode !== "block") return;
    document.querySelectorAll(`.${CENSOR_CLASS} video`).forEach((v) => stopVideoPlayback(v));
  }, 500);
}

/**
 * Extra lock for YouTube global hover preview overlay.
 * YouTube can recreate #video-preview's <video> nodes and force-play them.
 * This watchdog keeps re-arming anti-play + pausing while overlay is active.
 * Only active in "block" mode.
 */
function startHoverPreviewGlobalLock() {
  if (window.__ycHoverPreviewGlobalLockStarted) return;
  window.__ycHoverPreviewGlobalLockStarted = true;

  setInterval(() => {
    if (!isEnabled || censorMode !== "block") return;

    const previewHost = document.querySelector("#video-preview");
    if (!previewHost) return;

    // If anything is censored anywhere, we don't want hover preview to autoplay.
    // (Simpler + more robust than trying to map overlay to a specific card.)
    const anyCensored = document.querySelector(`.${CENSOR_CLASS}`);
    if (!anyCensored) return;

    // Re-arm anti-play and pause any overlay preview videos.
    armAntiPlayForVideosUnder(previewHost);
    previewHost.querySelectorAll("video").forEach((v) => stopVideoPlayback(v));
  }, 150);
}

/**
 * Block hover-preview by listening to mouseenter on thumbnail containers.
 * If the container is censored, immediately stop any preview video.
 * Only relevant in "block" mode.
 */
function attachHoverPreviewBlocker(root = document) {
  root.querySelectorAll("ytd-thumbnail, a#thumbnail, #video-preview, ytd-video-preview").forEach((el) => {
    if (el.dataset.ycHoverBlockAttached) return;
    el.dataset.ycHoverBlockAttached = "true";

    el.addEventListener(
      "mouseenter",
      () => {
        if (!isEnabled || censorMode !== "block") return;
        if (!el.classList.contains(CENSOR_CLASS) && !el.dataset.censoredByExtension) return;
        el.querySelectorAll("video").forEach((v) => stopVideoPlayback(v));
      },
      true
    );
  });
}

/**
 * Global click blocker (capture) to prevent any navigation that slips through.
 * Some YouTube elements handle navigation at document/window level, so blocking on card
 * is sometimes not enough.
 * Only active in "block" mode.
 */
function startGlobalNavigationBlocker() {
  if (window.__ycGlobalNavBlockerStarted) return;
  window.__ycGlobalNavBlockerStarted = true;

  const shouldBlock = (target) => {
    if (!target) return false;
    // Only block in "block" mode
    if (censorMode !== "block") return false;

    // If the click is inside a censored element or inside a card that contains one
    const censored = target.closest?.(`.${CENSOR_CLASS}`);
    if (censored) return true;

    const card = target.closest?.(
      "ytd-video-renderer, ytd-grid-video-renderer, ytd-rich-item-renderer, ytd-compact-video-renderer, ytd-playlist-video-renderer, ytd-reel-item-renderer, ytd-reel-video-renderer, ytd-rich-grid-media, ytd-rich-grid-slim-media, ytd-rich-section-renderer"
    );
    if (card && card.querySelector?.(`.${CENSOR_CLASS}`)) return true;

    // Sometimes the clickable element is outside the blurred node but still within the anchor
    const a = target.closest?.("a[href]");
    if (a) {
      const aCensored = a.closest?.(`.${CENSOR_CLASS}`);
      if (aCensored) return true;
      const aCard = a.closest?.(
        "ytd-video-renderer, ytd-grid-video-renderer, ytd-rich-item-renderer, ytd-compact-video-renderer, ytd-playlist-video-renderer, ytd-reel-item-renderer, ytd-reel-video-renderer, ytd-rich-grid-media, ytd-rich-grid-slim-media, ytd-rich-section-renderer"
      );
      if (aCard && aCard.querySelector?.(`.${CENSOR_CLASS}`)) return true;
    }

    return false;
  };

  const stop = (e) => {
    if (!isEnabled) return;
    const t = e.target;
    if (!shouldBlock(t)) return;

    e.preventDefault();
    e.stopPropagation();
    e.stopImmediatePropagation?.();
    return false;
  };

  // Capture phase to beat YouTube handlers
  ["click", "auxclick", "mousedown", "mouseup", "pointerdown", "pointerup", "touchstart", "touchend", "contextmenu"].forEach((evt) => {
    document.addEventListener(evt, stop, true);
  });

  // Keyboard navigation (Enter/Space) can open links
  document.addEventListener(
    "keydown",
    (e) => {
      if (!isEnabled) return;
      const active = document.activeElement;
      if (!shouldBlock(active)) return;
      if (e.key === "Enter" || e.key === " ") {
        e.preventDefault();
        e.stopPropagation();
        e.stopImmediatePropagation?.();
        return false;
      }
    },
    true
  );
}

// ============================================================================
// Storage Listener (untuk popup on/off + mode change)
// ============================================================================

chrome.storage.onChanged.addListener((changes, areaName) => {
  if (areaName !== "local") return;

  // Handle extension enable/disable
  if (changes.extensionEnabled) {
    isEnabled = changes.extensionEnabled.newValue;
    console.log("Extension enabled:", isEnabled);

    if (isEnabled) {
      scanAndProcessVideos();
    }
  }

  // Handle censor mode change
  if (changes.censorMode) {
    const newMode = changes.censorMode.newValue;
    if (newMode && newMode !== censorMode) {
      console.log("Censor mode changed:", censorMode, "→", newMode);
      censorMode = newMode;

      // Re-inject CSS with the new mode's rules
      ensureCensorStyleInjected();

      // Update labels on already-censored elements
      document.querySelectorAll(`.${CENSOR_LABEL_CLASS}`).forEach((label) => {
        label.textContent = censorMode === "block" ? "🔞 Censored" : "🔍 Hover to Reveal";
      });

      // If switching to block mode, arm navigation blockers
      if (censorMode === "block") {
        // Re-arm click blockers on all censored cards
        document.querySelectorAll(`.${CENSOR_CLASS}`).forEach((el) => {
          const card = el.closest(
            "ytd-video-renderer, ytd-grid-video-renderer, ytd-rich-item-renderer, ytd-compact-video-renderer, ytd-playlist-video-renderer, ytd-reel-item-renderer, ytd-reel-video-renderer, ytd-rich-grid-media, ytd-rich-grid-slim-media"
          );
          if (card) blockCardNavigation(card);
        });

        attachHoverPreviewBlocker(document);
        startHoverPreviewGlobalLock();
        startGlobalNavigationBlocker();
        startCensoredVideoWatchdog();
      }
    }
  }
});

// ============================================================================
// Start on page load
// ============================================================================

if (document.readyState === "loading") {
  document.addEventListener("DOMContentLoaded", start);
} else {
  start();
}

/**
 * Prevent navigation/clicks on censored content (only used in "block" mode)
 */
function blockClicksUnder(rootEl) {
  try {
    if (!rootEl) return;

    // Mark once
    if (rootEl.dataset.ycClickBlockArmed) return;
    rootEl.dataset.ycClickBlockArmed = "true";

    const stop = (e) => {
      // Only block in "block" mode
      if (censorMode !== "block") return;
      // Only block if click is within censored area
      const target = e.target;
      if (!target) return;
      if (!rootEl.classList?.contains(CENSOR_CLASS) && !rootEl.querySelector?.(`.${CENSOR_CLASS}`)) return;

      e.preventDefault();
      e.stopPropagation();
      e.stopImmediatePropagation?.();
      return false;
    };

    // Capture phase so we beat YouTube handlers
    ["click", "auxclick", "mousedown", "mouseup", "pointerdown", "pointerup", "touchstart", "touchend"].forEach((evt) => {
      rootEl.addEventListener(evt, stop, true);
    });

    // Also block keyboard navigation when focused
    rootEl.addEventListener(
      "keydown",
      (e) => {
        if (censorMode !== "block") return;
        if (!rootEl.classList?.contains(CENSOR_CLASS) && !rootEl.querySelector?.(`.${CENSOR_CLASS}`)) return;
        if (e.key === "Enter" || e.key === " ") {
          e.preventDefault();
          e.stopPropagation();
          e.stopImmediatePropagation?.();
          return false;
        }
      },
      true
    );
  } catch {
    // ignore
  }
}

function blockCardNavigation(card) {
  if (!card) return;

  // Block at card-level
  blockClicksUnder(card);

  // Additionally neutralize immediate anchors (thumbnail/title)
  try {
    card.querySelectorAll?.("a#thumbnail, a#video-title, a.yt-simple-endpoint[href]").forEach((a) => {
      if (a.dataset.ycHrefBlocked) return;
      a.dataset.ycHrefBlocked = "true";
      // keep href intact (so you can inspect) but prevent activation
      a.addEventListener(
        "click",
        (e) => {
          if (censorMode !== "block") return;
          if (!card.querySelector?.(`.${CENSOR_CLASS}`)) return;
          e.preventDefault();
          e.stopPropagation();
          e.stopImmediatePropagation?.();
          return false;
        },
        true
      );
    });
  } catch {
    // ignore
  }
}
