/* SmartAgri AI - Shared Frontend Logic & Detection Workflow */

document.addEventListener("DOMContentLoaded", () => {
  initDetectionPage();
});

async function initDetectionPage() {
  const form = document.getElementById("detectionForm");
  if (!form) return;

  const userNameEl = document.getElementById("userName");
  const locationEl = document.getElementById("locationInput");
  const stateEl = document.getElementById("stateInput");
  const plantSelectEl = document.getElementById("plantType");
  const growthStageEl = document.getElementById("growthStage");
  const plantConditionEl = document.getElementById("plantCondition");

  const fileInput = document.getElementById("leafImageInput");
  const dropZone = document.getElementById("dropZone");
  const browseBtn = document.getElementById("browseImageBtn");
  const previewContainer = document.getElementById("previewContainer");
  const imagePreview = document.getElementById("imagePreview");
  const fileNameLabel = document.getElementById("fileNameLabel");
  const fileSizeLabel = document.getElementById("fileSizeLabel");
  const replaceBtn = document.getElementById("replaceImageBtn");
  const removeBtn = document.getElementById("removeImageBtn");
  const fileErrEl = document.getElementById("fileValidationError");

  const analyzeBtn = document.getElementById("analyzeBtn");
  const readinessHint = document.getElementById("formReadinessHint");
  const modelAlert = document.getElementById("modelUnavailableAlert");
  const modelAlertText = document.getElementById("modelUnavailableText");
  const predErrAlert = document.getElementById("predictionErrorAlert");
  const predErrText = document.getElementById("predictionErrorText");

  const progressWrap = document.getElementById("uploadProgressWrap");
  const progressBar = document.getElementById("uploadProgressBar");
  const progressPct = document.getElementById("uploadProgressPct");
  const progressLabel = document.getElementById("uploadProgressLabel");
  const loadingOverlay = document.getElementById("analysisLoadingOverlay");

  const MAX_BYTES = 16 * 1024 * 1024;
  const ALLOWED_EXT = ["jpg", "jpeg", "png"];
  let selectedFile = null;
  let modelAvailable = true;

  // Dynamically load supported plant categories from backend
  try {
    const res = await fetch("/api/plants");
    const data = await res.json();
    if (!res.ok || !data.model_available || !Array.isArray(data.plants) || data.plants.length === 0) {
      modelAvailable = false;
      modelAlert.classList.remove("d-none");
      modelAlertText.textContent = data.message || "Trained plant disease model is unavailable. Please run training first.";
      plantSelectEl.innerHTML = '<option value="" selected disabled>Model unavailable</option>';
    } else {
      modelAvailable = true;
      const currentVal = plantSelectEl.value;
      plantSelectEl.innerHTML = '<option value="" selected disabled>Select supported plant category...</option>';
      data.plants.forEach((plant) => {
        const opt = document.createElement("option");
        opt.value = plant;
        opt.textContent = plant;
        plantSelectEl.appendChild(opt);
      });
      if (currentVal && data.plants.includes(currentVal)) {
        plantSelectEl.value = currentVal;
      }
    }
  } catch {
    modelAvailable = false;
    modelAlert.classList.remove("d-none");
    modelAlertText.textContent = "Unable to connect to backend API to load supported plants.";
  }

  function updateAnalyzeButtonState() {
    const allFieldsFilled =
      userNameEl.value.trim().length > 0 &&
      locationEl.value.trim().length > 0 &&
      stateEl.value.trim().length > 0 &&
      plantSelectEl.value.trim().length > 0 &&
      growthStageEl.value.trim().length > 0 &&
      plantConditionEl.value.trim().length > 0 &&
      selectedFile !== null;

    analyzeBtn.disabled = !(modelAvailable && allFieldsFilled);
    if (!modelAvailable) {
      readinessHint.textContent = "Analysis disabled until the trained ML model is available.";
    } else if (allFieldsFilled) {
      readinessHint.textContent = "All required inputs ready. Click to analyze leaf image.";
    } else {
      readinessHint.textContent = "Complete all required fields and upload a valid leaf image to enable analysis.";
    }
  }

  [userNameEl, locationEl, stateEl, plantSelectEl, growthStageEl, plantConditionEl].forEach((el) => {
    el.addEventListener("input", updateAnalyzeButtonState);
    el.addEventListener("change", updateAnalyzeButtonState);
  });

  function showFileError(msg) {
    fileErrEl.textContent = msg;
    fileErrEl.classList.remove("d-none");
  }

  function clearFileError() {
    fileErrEl.textContent = "";
    fileErrEl.classList.add("d-none");
  }

  function formatBytes(bytes) {
    if (bytes < 1024) return `${bytes} B`;
    if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(1)} KB`;
    return `${(bytes / (1024 * 1024)).toFixed(2)} MB`;
  }

  function handleSelectedFile(file) {
    clearFileError();
    predErrAlert.classList.add("d-none");
    if (!file) return;

    const ext = file.name.includes(".") ? file.name.split(".").pop().toLowerCase() : "";
    if (!ALLOWED_EXT.includes(ext)) {
      showFileError("Invalid file format. Please upload a JPG, JPEG, or PNG leaf image.");
      return;
    }
    if (file.size <= 0 || file.size > MAX_BYTES) {
      showFileError("File size must be greater than 0 bytes and under 16 MB.");
      return;
    }

    selectedFile = file;
    const reader = new FileReader();
    reader.onload = (e) => {
      imagePreview.src = e.target.result;
      fileNameLabel.textContent = file.name;
      fileSizeLabel.textContent = formatBytes(file.size);
      dropZone.classList.add("d-none");
      previewContainer.classList.remove("d-none");
      updateAnalyzeButtonState();
    };
    reader.readAsDataURL(file);
  }

  function clearSelectedFile() {
    selectedFile = null;
    fileInput.value = "";
    imagePreview.src = "#";
    previewContainer.classList.add("d-none");
    dropZone.classList.remove("d-none");
    progressWrap.classList.add("d-none");
    clearFileError();
    updateAnalyzeButtonState();
  }

  browseBtn.addEventListener("click", (e) => {
    e.stopPropagation();
    fileInput.click();
  });
  dropZone.addEventListener("click", () => fileInput.click());
  dropZone.addEventListener("keydown", (e) => {
    if (e.key === "Enter" || e.key === " ") {
      e.preventDefault();
      fileInput.click();
    }
  });
  replaceBtn.addEventListener("click", () => fileInput.click());
  removeBtn.addEventListener("click", clearSelectedFile);

  fileInput.addEventListener("change", () => {
    if (fileInput.files && fileInput.files[0]) {
      handleSelectedFile(fileInput.files[0]);
    }
  });

  ["dragenter", "dragover"].forEach((evtName) => {
    dropZone.addEventListener(evtName, (e) => {
      e.preventDefault();
      e.stopPropagation();
      dropZone.classList.add("dragover");
    });
  });
  ["dragleave", "drop"].forEach((evtName) => {
    dropZone.addEventListener(evtName, (e) => {
      e.preventDefault();
      e.stopPropagation();
      dropZone.classList.remove("dragover");
    });
  });
  dropZone.addEventListener("drop", (e) => {
    const dt = e.dataTransfer;
    if (dt && dt.files && dt.files[0]) {
      handleSelectedFile(dt.files[0]);
    }
  });

  function setStage(activeNum) {
    const items = document.querySelectorAll("#stageList .sa-stage-item");
    items.forEach((item) => {
      const stage = Number(item.dataset.stage);
      const icon = item.querySelector("i");
      item.classList.remove("active", "done");
      if (stage < activeNum) {
        item.classList.add("done");
        icon.className = "bi bi-check-circle-fill text-success";
      } else if (stage === activeNum) {
        item.classList.add("active");
        icon.className = "bi bi-arrow-right-circle-fill text-success";
      } else {
        icon.className = "bi bi-circle";
      }
    });
  }

  form.addEventListener("submit", (e) => {
    e.preventDefault();
    predErrAlert.classList.add("d-none");

    if (!modelAvailable) {
      predErrText.textContent = "Trained ML model is unavailable.";
      predErrAlert.classList.remove("d-none");
      return;
    }

    if (!selectedFile) {
      showFileError("Please upload a leaf image before analyzing.");
      return;
    }

    const formData = new FormData(form);
    formData.set("leaf_image", selectedFile);

    analyzeBtn.disabled = true;
    progressWrap.classList.remove("d-none");
    progressBar.style.width = "10%";
    progressPct.textContent = "10%";
    progressLabel.textContent = "Uploading leaf image...";

    loadingOverlay.classList.add("active");
    loadingOverlay.setAttribute("aria-hidden", "false");
    setStage(1);

    let stageTimer1 = setTimeout(() => setStage(2), 450);
    let stageTimer2 = setTimeout(() => setStage(3), 950);
    let stageTimer3 = setTimeout(() => setStage(4), 1500);

    const xhr = new XMLHttpRequest();
    xhr.open("POST", "/api/predict", true);

    xhr.upload.onprogress = (evt) => {
      if (evt.lengthComputable) {
        const pct = Math.min(95, Math.max(15, Math.round((evt.loaded / evt.total) * 100)));
        progressBar.style.width = `${pct}%`;
        progressPct.textContent = `${pct}%`;
        if (pct >= 90) {
          progressLabel.textContent = "Processing image & predicting...";
        }
      }
    };

    xhr.onload = () => {
      clearTimeout(stageTimer1);
      clearTimeout(stageTimer2);
      clearTimeout(stageTimer3);
      let resp = {};
      try {
        resp = JSON.parse(xhr.responseText);
      } catch {
        resp = { error: "Unexpected response from backend server." };
      }

      if (xhr.status >= 200 && xhr.status < 300 && resp.redirect_url) {
        progressBar.style.width = "100%";
        progressPct.textContent = "100%";
        progressLabel.textContent = "Analysis complete! Redirecting...";
        setStage(5);
        window.location.href = resp.redirect_url;
      } else {
        loadingOverlay.classList.remove("active");
        loadingOverlay.setAttribute("aria-hidden", "true");
        progressWrap.classList.add("d-none");
        predErrText.textContent = resp.error || "Analysis failed. Please verify your inputs and try again.";
        predErrAlert.classList.remove("d-none");
        updateAnalyzeButtonState();
      }
    };

    xhr.onerror = () => {
      clearTimeout(stageTimer1);
      clearTimeout(stageTimer2);
      clearTimeout(stageTimer3);
      loadingOverlay.classList.remove("active");
      loadingOverlay.setAttribute("aria-hidden", "true");
      progressWrap.classList.add("d-none");
      predErrText.textContent = "Network error while contacting Flask backend.";
      predErrAlert.classList.remove("d-none");
      updateAnalyzeButtonState();
    };

    xhr.send(formData);
  });

  updateAnalyzeButtonState();
}
