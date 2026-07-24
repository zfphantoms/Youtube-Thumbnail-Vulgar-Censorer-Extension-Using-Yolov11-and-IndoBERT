/**
 * Background service worker
 * Handles extension state dan komunikasi antar components
 */

// Initialize extension state
chrome.runtime.onInstalled.addListener(() => {
  chrome.storage.local.set({
    extensionEnabled: true,
    apiUrl: "http://localhost:5000",
    autoClassify: true,
    censorMode: "block" // "blur" = hover to reveal, "block" = full block
  });
});

// Listen untuk messages dari popup
chrome.runtime.onMessage.addListener((request, sender, sendResponse) => {
  if (request.action === "toggleExtension") {
    chrome.storage.local.set({ extensionEnabled: request.enabled });
    sendResponse({ success: true });
  }
});
