/* SmartAgri AI - Detection History Table & Filtering */

document.addEventListener("DOMContentLoaded", () => {
  const searchInput = document.getElementById("histSearch");
  const plantSelect = document.getElementById("histPlant");
  const diseaseSelect = document.getElementById("histDisease");
  const startDate = document.getElementById("histStartDate");
  const endDate = document.getElementById("histEndDate");
  const applyBtn = document.getElementById("histApplyBtn");
  const resetBtn = document.getElementById("histResetBtn");
  const tbody = document.getElementById("historyTableBody");
  const countLabel = document.getElementById("histCountLabel");

  function statusBadge(status) {
    if (status === "Healthy") {
      return '<span class="sa-status-badge sa-status-healthy">Healthy</span>';
    }
    if (status === "Diseased") {
      return '<span class="sa-status-badge sa-status-diseased">Diseased</span>';
    }
    return '<span class="sa-status-badge sa-status-uncertain">Uncertain</span>';
  }

  function escapeHtml(text) {
    const div = document.createElement("div");
    div.textContent = text ?? "";
    return div.innerHTML;
  }

  async function loadHistory() {
    const params = new URLSearchParams();
    if (searchInput.value.trim()) params.set("search", searchInput.value.trim());
    if (plantSelect.value) params.set("plant", plantSelect.value);
    if (diseaseSelect.value) params.set("disease", diseaseSelect.value);
    if (startDate.value) params.set("start_date", startDate.value);
    if (endDate.value) params.set("end_date", endDate.value);

    const res = await fetch(`/api/history?${params.toString()}`);
    const data = await res.json();

    // Populate disease dropdown options once without losing selection
    const prevDisease = diseaseSelect.value;
    if (Array.isArray(data.available_diseases)) {
      diseaseSelect.innerHTML = '<option value="">All Diseases</option>';
      data.available_diseases.forEach((d) => {
        const opt = document.createElement("option");
        opt.value = d;
        opt.textContent = d;
        diseaseSelect.appendChild(opt);
      });
      if (prevDisease) diseaseSelect.value = prevDisease;
    }

    countLabel.textContent = `Showing ${data.count} completed analysis record${data.count === 1 ? "" : "s"}`;

    if (!data.records || data.records.length === 0) {
      tbody.innerHTML = `
        <tr>
          <td colspan="10" class="text-center py-5 text-muted">
            <i class="bi bi-inbox fs-3 d-block mb-2"></i>
            No completed detection records match your criteria.
            <div class="mt-2"><a href="/detection" class="btn btn-sm btn-success">Analyze a Leaf</a></div>
          </td>
        </tr>
      `;
      return;
    }

    tbody.innerHTML = data.records
      .map(
        (r) => `
        <tr>
          <td class="font-mono fw-bold">#${r.analysis_id}</td>
          <td class="fw-semibold">${escapeHtml(r.user_name)}</td>
          <td>${escapeHtml(r.plant_type)}</td>
          <td class="small text-muted">${escapeHtml(r.location)}, ${escapeHtml(r.state)}</td>
          <td>
            <img src="/static/uploads/${encodeURIComponent(r.image_filename)}" alt="Leaf #${r.analysis_id}" class="sa-thumb">
          </td>
          <td class="fw-semibold">${escapeHtml(r.predicted_disease)}</td>
          <td>${statusBadge(r.prediction_status)}</td>
          <td class="font-mono">${(Number(r.confidence_score) * 100).toFixed(1)}%</td>
          <td class="small font-mono text-muted">${escapeHtml(r.analysis_date.slice(0, 19).replace("T", " "))}</td>
          <td class="text-end">
            <a href="/results/${r.analysis_id}" class="btn btn-sm btn-outline-success fw-semibold me-1">View Report</a>
            <a href="/api/report/${r.analysis_id}/pdf" class="btn btn-sm btn-outline-secondary" title="Download PDF"><i class="bi bi-file-earmark-pdf"></i></a>
          </td>
        </tr>
      `
      )
      .join("");
  }

  applyBtn.addEventListener("click", loadHistory);
  searchInput.addEventListener("keydown", (e) => {
    if (e.key === "Enter") loadHistory();
  });
  resetBtn.addEventListener("click", () => {
    searchInput.value = "";
    plantSelect.value = "";
    diseaseSelect.value = "";
    startDate.value = "";
    endDate.value = "";
    loadHistory();
  });

  loadHistory();
});
