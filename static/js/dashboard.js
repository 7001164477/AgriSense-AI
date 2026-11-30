/* SmartAgri AI - Interactive Plotly Analytics Dashboard */

document.addEventListener("DOMContentLoaded", () => {
  const applyBtn = document.getElementById("dashApplyFilters");
  const resetBtn = document.getElementById("dashResetFilters");
  const plantFilter = document.getElementById("dashPlantFilter");
  const startDate = document.getElementById("dashStartDate");
  const endDate = document.getElementById("dashEndDate");

  async function loadDashboard() {
    const params = new URLSearchParams();
    if (plantFilter.value) params.set("plant", plantFilter.value);
    if (startDate.value) params.set("start_date", startDate.value);
    if (endDate.value) params.set("end_date", endDate.value);

    const res = await fetch(`/api/analytics?${params.toString()}`);
    const data = await res.json();

    renderKpis(data.kpis);
    const emptyState = document.getElementById("dashEmptyState");
    if (!data.has_db_records) {
      emptyState.classList.remove("d-none");
    } else {
      emptyState.classList.add("d-none");
    }

    renderCharts(data);
  }

  applyBtn.addEventListener("click", loadDashboard);
  resetBtn.addEventListener("click", () => {
    plantFilter.value = "";
    startDate.value = "";
    endDate.value = "";
    loadDashboard();
  });

  loadDashboard();
});

function renderKpis(kpis) {
  document.getElementById("kpiUsers").textContent = kpis.total_users ?? 0;
  document.getElementById("kpiImages").textContent = kpis.total_images_analyzed ?? 0;
  document.getElementById("kpiPlants").textContent = kpis.total_plant_categories ?? 0;
  document.getElementById("kpiDiseases").textContent = kpis.total_disease_categories ?? 0;
  document.getElementById("kpiHealthy").textContent = kpis.healthy_predictions ?? 0;
  document.getElementById("kpiDiseased").textContent = kpis.diseased_predictions ?? 0;
}

function showEmptyPlot(elementId, message) {
  const el = document.getElementById(elementId);
  Plotly.purge(el);
  el.innerHTML = `<div class="d-flex align-items-center justify-content-center h-100 text-muted small text-center p-4" style="min-height: 320px;">${message}</div>`;
}

const baseLayout = {
  margin: { t: 20, r: 20, b: 55, l: 55 },
  paper_bgcolor: "rgba(0,0,0,0)",
  plot_bgcolor: "rgba(0,0,0,0)",
  font: { family: "Plus Jakarta Sans, sans-serif", size: 12, color: "#14241b" },
};

const plotlyConfig = { responsive: true, displayModeBar: false };

function renderCharts(data) {
  const c = data.charts;

  // 1. Healthy vs Diseased Pie
  if (c.healthy_vs_diseased.labels.length > 0) {
    const colorMap = { Healthy: "#197a47", Diseased: "#dc2626", Uncertain: "#d97706" };
    Plotly.newPlot(
      "chartHealthyPie",
      [
        {
          type: "pie",
          labels: c.healthy_vs_diseased.labels,
          values: c.healthy_vs_diseased.values,
          marker: { colors: c.healthy_vs_diseased.labels.map((l) => colorMap[l] || "#64748b") },
          textinfo: "label+percent",
        },
      ],
      { ...baseLayout, margin: { t: 20, r: 20, b: 20, l: 20 } },
      plotlyConfig
    );
  } else {
    showEmptyPlot("chartHealthyPie", "No completed predictions yet. Run a leaf analysis to populate this chart.");
  }

  // 2. Disease Category Distribution Bar
  if (c.disease_distribution.labels.length > 0) {
    Plotly.newPlot(
      "chartDiseaseBar",
      [
        {
          type: "bar",
          x: c.disease_distribution.labels,
          y: c.disease_distribution.values,
          marker: { color: "#197a47" },
        },
      ],
      { ...baseLayout, xaxis: { tickangle: -25 }, yaxis: { title: "Analyses", dtick: 1 } },
      plotlyConfig
    );
  } else {
    showEmptyPlot("chartDiseaseBar", "No disease records available for the selected filters.");
  }

  // 3. Plant-wise Disease Analysis
  if (c.plant_wise_analysis.plants.length > 0) {
    Plotly.newPlot(
      "chartPlantBar",
      [
        { name: "Healthy", type: "bar", x: c.plant_wise_analysis.plants, y: c.plant_wise_analysis.healthy, marker: { color: "#22c55e" } },
        { name: "Diseased", type: "bar", x: c.plant_wise_analysis.plants, y: c.plant_wise_analysis.diseased, marker: { color: "#ef4444" } },
        { name: "Uncertain", type: "bar", x: c.plant_wise_analysis.plants, y: c.plant_wise_analysis.uncertain, marker: { color: "#f59e0b" } },
      ],
      { ...baseLayout, barmode: "group", yaxis: { title: "Count", dtick: 1 } },
      plotlyConfig
    );
  } else {
    showEmptyPlot("chartPlantBar", "No plant-level prediction records yet.");
  }

  // 4. Location-wise Plant Analysis
  if (c.location_analysis.locations.length > 0) {
    Plotly.newPlot(
      "chartLocationBar",
      [
        {
          type: "bar",
          x: c.location_analysis.locations,
          y: c.location_analysis.counts,
          marker: { color: "#113624" },
        },
      ],
      { ...baseLayout, xaxis: { tickangle: -20 }, yaxis: { title: "Submissions", dtick: 1 } },
      plotlyConfig
    );
  } else {
    showEmptyPlot("chartLocationBar", "No regional submissions recorded yet.");
  }

  // 5. Disease Frequency Donut
  if (c.disease_frequency.labels.length > 0) {
    Plotly.newPlot(
      "chartDiseaseDonut",
      [
        {
          type: "pie",
          hole: 0.52,
          labels: c.disease_frequency.labels,
          values: c.disease_frequency.values,
          textinfo: "label+value",
        },
      ],
      { ...baseLayout, margin: { t: 20, r: 20, b: 20, l: 20 } },
      plotlyConfig
    );
  } else {
    showEmptyPlot("chartDiseaseDonut", "No disease frequency records yet.");
  }

  // 6. Detection History Line Chart
  if (c.detection_history.dates.length > 0) {
    Plotly.newPlot(
      "chartHistoryLine",
      [
        { name: "Total", type: "scatter", mode: "lines+markers", x: c.detection_history.dates, y: c.detection_history.total, line: { color: "#113624", width: 2.5 } },
        { name: "Healthy", type: "scatter", mode: "lines+markers", x: c.detection_history.dates, y: c.detection_history.healthy, line: { color: "#22c55e" } },
        { name: "Diseased", type: "scatter", mode: "lines+markers", x: c.detection_history.dates, y: c.detection_history.diseased, line: { color: "#ef4444" } },
      ],
      { ...baseLayout, yaxis: { title: "Daily Analyses", dtick: 1 } },
      plotlyConfig
    );
  } else {
    showEmptyPlot("chartHistoryLine", "No detection timeline points yet.");
  }

  // 7. Model Performance Comparison Bar Chart
  if (c.model_performance && c.model_performance.length > 0) {
    const names = c.model_performance.map((m) => m.model_name);
    Plotly.newPlot(
      "chartModelPerf",
      [
        { name: "Accuracy", type: "bar", x: names, y: c.model_performance.map((m) => +(m.accuracy * 100).toFixed(2)), marker: { color: "#113624" } },
        { name: "Precision", type: "bar", x: names, y: c.model_performance.map((m) => +(m.precision * 100).toFixed(2)), marker: { color: "#197a47" } },
        { name: "Recall", type: "bar", x: names, y: c.model_performance.map((m) => +(m.recall * 100).toFixed(2)), marker: { color: "#4ade80" } },
        { name: "F1-Score", type: "bar", x: names, y: c.model_performance.map((m) => +(m.f1_score * 100).toFixed(2)), marker: { color: "#0ea5e9" } },
      ],
      { ...baseLayout, barmode: "group", yaxis: { title: "Score (%)", range: [0, 105] } },
      plotlyConfig
    );
  } else {
    showEmptyPlot("chartModelPerf", "Model evaluation benchmarks unavailable. Train the models first.");
  }

  // 8. Confusion Matrix Heatmap
  if (c.confusion_matrix && c.confusion_matrix.labels.length > 0) {
    Plotly.newPlot(
      "chartConfusionMatrix",
      [
        {
          type: "heatmap",
          z: c.confusion_matrix.z,
          x: c.confusion_matrix.labels,
          y: c.confusion_matrix.labels,
          colorscale: "Greens",
          hoverongaps: false,
        },
      ],
      {
        ...baseLayout,
        margin: { t: 25, r: 20, b: 80, l: 95 },
        xaxis: { title: "Predicted", tickangle: -30 },
        yaxis: { title: "Actual", autorange: "reversed" },
      },
      plotlyConfig
    );
  } else {
    showEmptyPlot("chartConfusionMatrix", "Confusion matrix unavailable until models are trained.");
  }

  // 9. Feature Correlation Heatmap
  if (c.feature_correlation && c.feature_correlation.labels.length > 0) {
    Plotly.newPlot(
      "chartFeatureCorr",
      [
        {
          type: "heatmap",
          z: c.feature_correlation.z,
          x: c.feature_correlation.labels,
          y: c.feature_correlation.labels,
          colorscale: "RdBu",
          zmin: -1,
          zmax: 1,
        },
      ],
      {
        ...baseLayout,
        margin: { t: 20, r: 20, b: 95, l: 105 },
        xaxis: { tickangle: -35 },
        yaxis: { autorange: "reversed" },
      },
      plotlyConfig
    );
  } else {
    showEmptyPlot("chartFeatureCorr", "Feature correlation CSV not generated yet.");
  }

  // 10. Color Feature Comparison Box Plot
  const boxData = c.color_box_plot;
  const srcObj = boxData.source === "live_records" ? boxData.live : boxData.dataset;
  const hasBox =
    srcObj.healthy.green.length > 0 ||
    srcObj.diseased.green.length > 0;

  if (hasBox) {
    const labelSuffix = boxData.source === "live_records" ? "Live" : "Dataset";
    const traces = [
      { type: "box", name: `Healthy Green (${labelSuffix})`, y: srcObj.healthy.green, marker: { color: "#197a47" } },
      { type: "box", name: `Diseased Green (${labelSuffix})`, y: srcObj.diseased.green, marker: { color: "#86efac" } },
      { type: "box", name: `Healthy Yellow (${labelSuffix})`, y: srcObj.healthy.yellow, marker: { color: "#eab308" } },
      { type: "box", name: `Diseased Yellow (${labelSuffix})`, y: srcObj.diseased.yellow, marker: { color: "#facc15" } },
      { type: "box", name: `Healthy Brown (${labelSuffix})`, y: srcObj.healthy.brown, marker: { color: "#92400e" } },
      { type: "box", name: `Diseased Brown (${labelSuffix})`, y: srcObj.diseased.brown, marker: { color: "#ef4444" } },
    ].filter((t) => t.y && t.y.length > 0);

    Plotly.newPlot(
      "chartColorBox",
      traces,
      { ...baseLayout, yaxis: { title: "Pixel Percentage (%)" }, xaxis: { tickangle: -18 } },
      plotlyConfig
    );
  } else {
    showEmptyPlot("chartColorBox", "No color feature box plot samples available yet.");
  }
}
