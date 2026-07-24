/**
 * Popup script
 */

// DOM elements
const toggleExtension = document.getElementById("toggleExtension");
const backendStatus = document.getElementById("backendStatus");
const apiUrl = document.getElementById("apiUrl");
const modeBlur = document.getElementById("modeBlur");
const modeBlock = document.getElementById("modeBlock");

// Load stored state
chrome.storage.local.get(["extensionEnabled", "apiUrl", "censorMode"], (items) => {
  toggleExtension.checked = items.extensionEnabled !== false;
  if (items.apiUrl) {
    apiUrl.textContent = items.apiUrl;
  }
  // Set censor mode radio button
  const mode = items.censorMode || "block";
  if (mode === "blur") {
    modeBlur.checked = true;
  } else {
    modeBlock.checked = true;
  }
});

// Toggle extension
toggleExtension.addEventListener("change", (e) => {
  const enabled = e.target.checked;
  chrome.storage.local.set({ extensionEnabled: enabled });
  chrome.runtime.sendMessage({ action: "toggleExtension", enabled: enabled });
});

// Censor mode change
modeBlur.addEventListener("change", () => {
  if (modeBlur.checked) {
    chrome.storage.local.set({ censorMode: "blur" });
  }
});

modeBlock.addEventListener("change", () => {
  if (modeBlock.checked) {
    chrome.storage.local.set({ censorMode: "block" });
  }
});

// Check backend status
async function checkBackendStatus() {
  try {
    const response = await fetch("http://localhost:5000/health", {
      method: "GET",
      headers: { "Content-Type": "application/json" }
    });
    
    if (response.ok) {
      const data = await response.json();
      backendStatus.className = "status-indicator online";
      backendStatus.innerHTML = `
        <span class="status-dot"></span>
        ✓ Backend Online
        <br/>
        <small>YOLO: ${data.yolo_loaded ? "✓" : "✗"} | IndoBERT: ${data.indobert_loaded ? "✓" : "✗"}</small>
      `;
    } else {
      throw new Error("Backend not responding");
    }
  } catch (e) {
    backendStatus.className = "status-indicator offline";
    backendStatus.innerHTML = `
      <span class="status-dot"></span>
      ✗ Backend Offline
      <br/>
      <small>${e.message}</small>
    `;
  }
}

// Check status on load dan setiap 5 detik
checkBackendStatus();
setInterval(checkBackendStatus, 5000);
