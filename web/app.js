const form = document.querySelector("#search-form");
const queryInput = document.querySelector("#query");
const modeInput = document.querySelector("#mode");
const volumesInput = document.querySelector("#volumes");
const submitButton = document.querySelector("#submit");
const statusBox = document.querySelector("#status");
const resultsBox = document.querySelector("#results");

function clearResults() {
  while (resultsBox.firstChild) resultsBox.removeChild(resultsBox.firstChild);
}

function makeResultCard(result) {
  const card = document.createElement("article");
  card.className = "result-card";

  const meta = document.createElement("div");
  meta.className = "result-meta";
  const ga = document.createElement("span");
  ga.className = "ga";
  ga.textContent = `GA${result.ga_volume}`;
  const page = document.createElement("span");
  page.className = "page";
  page.textContent = `PDF p. ${result.pdf_page}${result.book_page ? ` · 书内 p. ${result.book_page}` : ""}`;
  const kind = document.createElement("span");
  kind.className = "source-kind";
  kind.textContent = result.source || "候选";
  meta.append(ga, page, kind);

  const quote = document.createElement("p");
  quote.className = "quote";
  quote.textContent = result.text;

  const bottom = document.createElement("div");
  bottom.className = "card-bottom";
  const filename = document.createElement("span");
  filename.className = "filename";
  filename.textContent = `${result.markdown} · ${result.anchor}`;
  const link = document.createElement("a");
  link.className = "source-link";
  link.href = result.source_url;
  link.target = "_blank";
  link.rel = "noopener";
  link.textContent = "查看本地原文 ↗";
  bottom.append(filename, link);

  card.append(meta, quote, bottom);
  return card;
}

async function search(event) {
  event.preventDefault();
  const query = queryInput.value.trim();
  if (!query) return;
  const volumes = volumesInput.value.trim().split(/\s+/).filter(Boolean);
  submitButton.disabled = true;
  submitButton.textContent = "检索中…";
  statusBox.className = "status loading";
  statusBox.textContent = "正在横跨全库寻找相近段落…";
  clearResults();

  try {
    const response = await fetch("/api/search", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ query, mode: modeInput.value, volumes, limit: 10, candidate_limit: 50 }),
    });
    const data = await response.json();
    if (!response.ok) throw new Error(data.error || "检索失败");
    const settings = data.settings || {};
    const scope = settings.shards_scanned === 96 ? "GA1–100" : `${settings.shards_scanned} 个分片`;
    statusBox.className = "status";
    statusBox.textContent = `已检索 ${scope} · 返回 ${data.results.length} 条候选`;
    data.results.forEach((result) => resultsBox.appendChild(makeResultCard(result)));
    if (!data.results.length) statusBox.textContent = "没有找到候选段落。可以换一种说法，或改用关键词检索。";
  } catch (error) {
    statusBox.className = "status";
    statusBox.textContent = error.message || "检索失败。";
  } finally {
    submitButton.disabled = false;
    submitButton.innerHTML = "开始检索 <span>↗</span>";
  }
}

form.addEventListener("submit", search);
document.querySelectorAll("[data-example]").forEach((button) => {
  button.addEventListener("click", () => {
    queryInput.value = button.dataset.example;
    queryInput.focus();
  });
});
