// Background service worker for Chrome Extension Manifest V3
// Only evaluates active tab URL on user prompt or when enabled

chrome.runtime.onInstalled.addListener(() => {
  chrome.storage.local.set({ extensionEnabled: true });
});

chrome.runtime.onMessage.addListener((request, sender, sendResponse) => {
  if (request.action === "updateBadge") {
    const { label, confidence } = request;
    let color = "#6c757d";
    let text = "?";

    if (label === "Legitimate") {
      color = "#28a745";
      text = "OK";
    } else if (label === "Phishing") {
      color = "#dc3545";
      text = "WARN";
    } else if (label === "Blocked") {
      color = "#fd7e14";
      text = "BLCK";
    }

    chrome.action.setBadgeBackgroundColor({ color: color });
    chrome.action.setBadgeText({ text: text });
    sendResponse({ status: "badgeUpdated" });
  }
});
