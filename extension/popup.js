// Popup script for Chrome extension
const API_URL = "http://127.0.0.1:8000/predict";
const API_KEY = "mtech-research-api-key-2026";

document.addEventListener("DOMContentLoaded", async () => {
  const urlBox = document.getElementById("urlContainer");
  const resultBox = document.getElementById("resultContainer");
  const checkBtn = document.getElementById("checkBtn");

  const [tab] = await chrome.tabs.query({ active: true, currentWindow: true });
  if (!tab || !tab.url) {
    urlBox.innerText = "No active URL found.";
    return;
  }

  urlBox.innerText = tab.url;

  checkBtn.addEventListener("click", async () => {
    resultBox.innerHTML = "<em>Analyzing features with local AI model...</em>";
    try {
      const resp = await fetch(API_URL, {
        method: "POST",
        headers: {
          "Content-Type": "application/json",
          "X-API-Key": API_KEY
        },
        body: JSON.stringify({ url: tab.url, fetch_live: false })
      });

      if (!resp.ok) {
        throw new Error(`API responded with status: ${resp.status}`);
      }

      const data = await resp.json();
      let badgeClass = "badge-unknown";
      if (data.label === "Legitimate") badgeClass = "badge-legit";
      else if (data.label === "Phishing") badgeClass = "badge-phish";
      else if (data.label === "Blocked") badgeClass = "badge-blocked";

      let reasonsHtml = "";
      if (data.top_reasons && data.top_reasons.length > 0) {
        reasonsHtml = "<ul class='reasons-list'>" +
          data.top_reasons.slice(0, 3).map(r => `<li>${r.plain_text}</li>`).join("") +
          "</ul>";
      }

      resultBox.innerHTML = `
        <div>
          <span class="badge ${badgeClass}">${data.label.toUpperCase()}</span>
          <span style="font-size: 12px; margin-left: 6px;">Prob: ${(data.phishing_probability * 100).toFixed(1)}%</span>
        </div>
        ${reasonsHtml}
      `;

      chrome.runtime.sendMessage({
        action: "updateBadge",
        label: data.label,
        confidence: data.confidence
      });

    } catch (err) {
      resultBox.innerHTML = `<span style="color:red; font-size:12px;">Local API offline (run 'uvicorn app.api:app --port 8000').</span>`;
    }
  });
});
