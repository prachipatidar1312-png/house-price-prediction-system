const form = document.querySelector("#predictForm");
const area = document.querySelector("#area_sqft");
const areaOut = document.querySelector("#areaOut");
const resetButton = document.querySelector("#resetButton");

const defaults = {
  area_sqft: 1450,
  bedrooms: 3,
  bathrooms: 2,
  age_years: 8,
  distance_km: 6.5,
  parking: 1,
  furnishing: 1,
};

function formatLakhs(value) {
  return `Rs ${Number(value).toLocaleString("en-IN", {
    maximumFractionDigits: 2,
  })} lakh`;
}

function readForm() {
  return Object.fromEntries(
    [...new FormData(form).entries()].map(([key, value]) => [key, Number(value)])
  );
}

function syncArea() {
  areaOut.value = Number(area.value).toLocaleString("en-IN");
}

function setDefaults() {
  for (const [key, value] of Object.entries(defaults)) {
    form.elements[key].value = value;
  }
  syncArea();
}

function renderFactors(factors) {
  const list = document.querySelector("#factorList");
  list.innerHTML = factors
    .map((factor) => {
      const sign = factor.impact >= 0 ? "+" : "";
      return `<article class="factor-item">
        <span>${factor.name}</span>
        <strong>${sign}${factor.impact} lakh</strong>
      </article>`;
    })
    .join("");
}

function renderBars(factors) {
  const maxImpact = Math.max(...factors.map((factor) => Math.abs(factor.impact)), 1);
  document.querySelector("#bars").innerHTML = factors
    .map((factor) => {
      const width = Math.max(8, (Math.abs(factor.impact) / maxImpact) * 100);
      const sign = factor.impact >= 0 ? "+" : "";
      return `<div class="bar-row">
        <header><span>${factor.name}</span><span>${sign}${factor.impact}</span></header>
        <div class="bar-track"><div class="bar-fill ${factor.direction}" style="width:${width}%"></div></div>
      </div>`;
    })
    .join("");
}

function renderMetrics(metrics) {
  document.querySelector("#r2Score").textContent = metrics.r2;
  document.querySelector("#maeScore").textContent = `${metrics.mae_lakhs}L`;
  document.querySelector("#sampleCount").textContent = Number(metrics.samples).toFixed(0);
}

async function predict() {
  const response = await fetch("/api/predict", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(readForm()),
  });
  const data = await response.json();
  if (!response.ok) {
    throw new Error(data.error || "Prediction failed");
  }

  document.querySelector("#price").textContent = formatLakhs(data.price_lakhs);
  document.querySelector("#range").textContent = `Range: ${formatLakhs(data.low_lakhs)} - ${formatLakhs(data.high_lakhs)}`;
  document.querySelector("#confidence").textContent = `${data.confidence}% fit`;
  renderFactors(data.top_factors);
  renderBars(data.top_factors);
  renderMetrics(data.metrics);
}

form.addEventListener("submit", (event) => {
  event.preventDefault();
  predict().catch((error) => {
    document.querySelector("#price").textContent = "Check inputs";
    document.querySelector("#range").textContent = error.message;
  });
});

area.addEventListener("input", syncArea);
resetButton.addEventListener("click", () => {
  setDefaults();
  predict();
});

setDefaults();
predict();
