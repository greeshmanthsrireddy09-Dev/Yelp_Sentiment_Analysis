const restaurantInput = document.getElementById("restaurantInput");
const analyzeRestaurantBtn = document.getElementById("analyzeRestaurantBtn");
const restaurantResultCard = document.getElementById("restaurantResultCard");
const restaurantTitle = document.getElementById("restaurantTitle");
const overallSentimentValue = document.getElementById("overallSentimentValue");
const totalReviewsValue = document.getElementById("totalReviewsValue");
const positiveRateValue = document.getElementById("positiveRateValue");
const negativeRateValue = document.getElementById("negativeRateValue");
const coverageText = document.getElementById("coverageText");
const positiveTerms = document.getElementById("positiveTerms");
const negativeTerms = document.getElementById("negativeTerms");
const samples = document.getElementById("samples");
const catalogInfo = document.getElementById("catalogInfo");

let reviewData = [];

function normalize(value) {
  return (value || "").toLowerCase().trim().replace(/\s+/g, " ");
}

function extractTopTerms(texts, limit = 5) {
  const stop = new Set(["the","and","for","was","with","this","that","have","had","our","their","were","from","very","but","not","you","your","they","them","his","her","its","all","are","just","too","out","about","into","over","under","after","before","there","here","what","when","where","which","would","could","should","been","being","food","place","restaurant","staff","service","really","also"]);
  const counts = new Map();
  for (const text of texts) {
    const tokens = (text.toLowerCase().match(/[a-zA-Z']+/g) || []);
    for (const token of tokens) {
      if (token.length > 2 && !stop.has(token)) {
        counts.set(token, (counts.get(token) || 0) + 1);
      }
    }
  }
  return [...counts.entries()].sort((a, b) => b[1] - a[1]).slice(0, limit).map((x) => x[0]);
}

function matchNames(query, names) {
  const q = normalize(query);
  if (!q) return [];

  const contains = names.filter((name) => {
    const n = normalize(name);
    return n.includes(q) || q.includes(n);
  });
  if (contains.length) return [...new Set(contains)];

  // Token overlap fallback
  const qTokens = new Set(q.split(" "));
  const scored = [];
  for (const name of names) {
    const nTokens = new Set(normalize(name).split(" "));
    let overlap = 0;
    for (const token of qTokens) {
      if (nTokens.has(token)) overlap += 1;
    }
    if (overlap >= 1) scored.push({ name, overlap });
  }
  if (scored.length) {
    scored.sort((a, b) => b.overlap - a.overlap);
    return scored.slice(0, 4).map((x) => x.name);
  }

  return [];
}

function renderTerms(container, terms, toneClass) {
  container.innerHTML = "";
  const items = terms.length ? terms : ["none"];
  for (const term of items) {
    const chip = document.createElement("span");
    chip.className = `chip ${toneClass}`;
    chip.textContent = term;
    container.appendChild(chip);
  }
}

function renderSamples(items) {
  samples.innerHTML = "";
  for (const item of items) {
    const tone = item.label === "positive" ? "good" : "bad";
    const card = document.createElement("article");
    card.className = "sample-card";
    card.innerHTML = `<p>${item.text}</p><p class="sample-meta ${tone}">${item.label.toUpperCase()} - ${(item.confidence * 100).toFixed(1)}%</p>`;
    samples.appendChild(card);
  }
}

function showError(message) {
  restaurantTitle.textContent = "";
  overallSentimentValue.textContent = "-";
  totalReviewsValue.textContent = "-";
  positiveRateValue.textContent = "-";
  negativeRateValue.textContent = "-";
  coverageText.textContent = message;
  positiveTerms.innerHTML = "";
  negativeTerms.innerHTML = "";
  samples.innerHTML = "";
  restaurantResultCard.classList.remove("hidden");
}

function analyzeRestaurant() {
  const name = restaurantInput.value.trim();
  if (!name) {
    showError("Please enter a restaurant name.");
    return;
  }

  const allNames = [...new Set(reviewData.map((r) => r.restaurant))];
  const matchedNames = matchNames(name, allNames);

  if (!matchedNames.length) {
    showError(`No close match found. Try: ${allNames.slice(0, 8).join(", ")}`);
    return;
  }

  const matched = reviewData.filter((r) => matchedNames.includes(r.restaurant));
  const positive = matched.filter((r) => r.label === "positive");
  const negative = matched.filter((r) => r.label === "negative");
  const total = matched.length;
  const positiveRatio = total ? positive.length / total : 0;
  const negativeRatio = total ? negative.length / total : 0;

  let overall = "Mixed";
  if (positiveRatio >= 0.65) overall = "Strongly Positive";
  else if (positiveRatio >= 0.55) overall = "Positive";
  else if (positiveRatio <= 0.35) overall = "Strongly Negative";
  else if (positiveRatio <= 0.45) overall = "Negative";

  const avgConf = total ? matched.reduce((a, b) => a + b.confidence, 0) / total : 0;

  restaurantTitle.textContent = `Matched: ${matchedNames.join(", ")}`;
  overallSentimentValue.textContent = overall;
  overallSentimentValue.className = `value ${positiveRatio >= 0.5 ? "good" : "bad"}`;
  totalReviewsValue.textContent = String(total);
  positiveRateValue.textContent = `${(positiveRatio * 100).toFixed(1)}%`;
  negativeRateValue.textContent = `${(negativeRatio * 100).toFixed(1)}%`;
  coverageText.textContent = `Average prediction confidence: ${(avgConf * 100).toFixed(1)}%`;

  renderTerms(positiveTerms, extractTopTerms(positive.map((x) => x.text)), "good");
  renderTerms(negativeTerms, extractTopTerms(negative.map((x) => x.text)), "bad");

  const sample = [...matched].sort((a, b) => b.confidence - a.confidence).slice(0, 4);
  renderSamples(sample);
  restaurantResultCard.classList.remove("hidden");
}

async function loadData() {
  const response = await fetch("./review_data.json");
  reviewData = await response.json();
  const uniqueRestaurants = new Set(reviewData.map((r) => r.restaurant)).size;
  catalogInfo.textContent = `Loaded ${reviewData.length.toLocaleString()} reviews across ${uniqueRestaurants.toLocaleString()} restaurants.`;
}

analyzeRestaurantBtn.addEventListener("click", analyzeRestaurant);
restaurantInput.addEventListener("keydown", (event) => {
  if (event.key === "Enter") analyzeRestaurant();
});

loadData().catch(() => {
  showError("Failed to load static sentiment data.");
});
