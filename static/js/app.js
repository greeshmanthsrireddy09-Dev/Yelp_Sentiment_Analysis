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

async function analyzeRestaurant() {
  const name = restaurantInput.value.trim();

  if (!name) {
    showRestaurantError("Please enter a restaurant name.");
    return;
  }

  setLoading(analyzeRestaurantBtn, true, "Analyze Restaurant", "Running Report...");

  try {
    const response = await fetch("/analyze-restaurant", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ name }),
    });

    const data = await response.json();

    if (!response.ok) {
      showRestaurantError(data.error || "Request failed.");
      return;
    }

    if (!data.found) {
      const suggestionText = (data.suggestions || []).length
        ? `Try: ${data.suggestions.join(", ")}`
        : "No suggestions available.";
      showRestaurantError(`${data.message} ${suggestionText}`);
      return;
    }

    renderRestaurantResult(data);
  } catch (error) {
    showRestaurantError("Network issue. Please try again.");
  } finally {
    setLoading(analyzeRestaurantBtn, false, "Analyze Restaurant", "Running Report...");
  }
}

function renderRestaurantResult(data) {
  restaurantTitle.textContent = `Matched: ${data.matched_restaurant_names.join(", ")}`;

  overallSentimentValue.textContent = data.overall_sentiment;
  overallSentimentValue.className = `value ${data.positive_ratio >= 0.5 ? "good" : "bad"}`;

  totalReviewsValue.textContent = String(data.total_reviews);
  positiveRateValue.textContent = `${(data.positive_ratio * 100).toFixed(1)}%`;
  negativeRateValue.textContent = `${(data.negative_ratio * 100).toFixed(1)}%`;

  coverageText.textContent = `Average prediction confidence: ${(data.average_confidence * 100).toFixed(1)}%`;

  renderTerms(positiveTerms, data.top_positive_terms, "good");
  renderTerms(negativeTerms, data.top_negative_terms, "bad");
  renderSamples(data.sample_reviews);

  restaurantResultCard.classList.remove("hidden");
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

function renderSamples(reviewItems) {
  samples.innerHTML = "";

  for (const item of reviewItems) {
    const card = document.createElement("article");
    const toneClass = item.label === "positive" ? "good" : "bad";

    card.className = "sample-card";
    card.innerHTML = `
      <p>${item.text}</p>
      <p class="sample-meta ${toneClass}">${item.label.toUpperCase()} - ${(item.confidence * 100).toFixed(1)}%</p>
    `;

    samples.appendChild(card);
  }
}

function showRestaurantError(message) {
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

function setLoading(button, isLoading, readyText, busyText) {
  button.disabled = isLoading;
  button.textContent = isLoading ? busyText : readyText;
}

analyzeRestaurantBtn.addEventListener("click", analyzeRestaurant);

restaurantInput.addEventListener("keydown", (event) => {
  if (event.key === "Enter") {
    analyzeRestaurant();
  }
});
