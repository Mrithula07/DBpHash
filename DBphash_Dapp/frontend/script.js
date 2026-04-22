// ── Image Preview ──────────────────────────────────────────────
function previewImage(inputId, wrapId, nameId, sizeId) {
  const input = document.getElementById(inputId);
  const file = input.files[0];
  if (!file) return;

  const imgId = wrapId + "Img";
  const reader = new FileReader();
  reader.onload = (e) => {
    document.getElementById(imgId).src = e.target.result;
    document.getElementById(wrapId).style.display = "block";
    document.getElementById(nameId).textContent = file.name;
    document.getElementById(sizeId).textContent = formatBytes(file.size);
  };
  reader.readAsDataURL(file);
}

function formatBytes(bytes) {
  if (bytes < 1024) return bytes + " B";
  if (bytes < 1048576) return (bytes / 1024).toFixed(1) + " KB";
  return (bytes / 1048576).toFixed(2) + " MB";
}

// ── Drag-and-drop feel ─────────────────────────────────────────
["regZone", "verZone"].forEach((id) => {
  const el = document.getElementById(id);
  el.addEventListener("dragover", (e) => {
    e.preventDefault();
    el.classList.add("dragover");
  });
  el.addEventListener("dragleave", () => el.classList.remove("dragover"));
  el.addEventListener("drop", () => el.classList.remove("dragover"));
});

// ── Loading state ──────────────────────────────────────────────
function setLoading(btnId, loading) {
  const btn = document.getElementById(btnId);
  btn.disabled = loading;
  loading ? btn.classList.add("loading") : btn.classList.remove("loading");
}

// ── Toast / Modal ──────────────────────────────────────────────
function showToast({ titleClass, title, score, scoreClass, msg }) {
  const titleEl = document.getElementById("toastTitle");
  titleEl.textContent = title;
  titleEl.className = "toast-title " + (titleClass || "");

  const scoreEl = document.getElementById("toastScore");
  if (score != null) {
    scoreEl.textContent = score;
    scoreEl.className = "toast-score " + (scoreClass || "");
    scoreEl.style.display = "block";
  } else {
    scoreEl.style.display = "none";
  }

  document.getElementById("toastMsg").textContent = msg;
  document.getElementById("toastOverlay").classList.add("show");
}

function closeToast() {
  document.getElementById("toastOverlay").classList.remove("show");
}

// ── Result card renderer ───────────────────────────────────────
function renderResult(
  containerId,
  cardClass,
  icon,
  statusLabel,
  tagText,
  rows,
) {
  const el = document.getElementById(containerId);
  const rowsHtml = rows
    .map(({ key, value, type }) => {
      let valHtml;
      if (type === "hash") {
        valHtml = `<span class="result-val hash">${value}</span>`;
      } else if (type === "badge") {
        const cls =
          value === true || value === "true" ? "pill-red" : "pill-green";
        const label = value === true || value === "true" ? "✗ NO" : "✓ YES";
        valHtml = `<span class="result-val"><span class="pill ${cls}">${label}</span></span>`;
      } else if (type === "bar") {
        const pct = Math.min(100, Math.round(parseFloat(value) * 100));
        const barClass = pct >= 80 ? "high" : pct >= 50 ? "mid" : "low";
        valHtml = `
        <div style="flex:1; min-width:120px">
          <div class="similarity-label">
            <span>0%</span><span style="color:var(--text);font-weight:700">${pct}%</span><span>100%</span>
          </div>
          <div class="similarity-bar-bg">
            <div class="similarity-bar-fill ${barClass}" style="width:${pct}%"></div>
          </div>
        </div>`;
      } else {
        valHtml = `<span class="result-val">${value}</span>`;
      }
      return `
      <div class="result-row">
        <span class="result-key">${key}</span>
        ${valHtml}
      </div>`;
    })
    .join("");

  el.className = `result-card ${cardClass}`;
  el.style.display = "block";
  el.innerHTML = `
    <div class="result-header">
      <span class="status-icon">${icon}</span>
      <span class="status-label">${statusLabel}</span>
      <span class="status-tag">${tagText}</span>
    </div>
    <div class="result-body">${rowsHtml}</div>`;
}

// ── REGISTER ──────────────────────────────────────────────────
async function registerImage() {
  const file = document.getElementById("registerFile").files[0];
  if (!file) {
    alert("Please select an image first.");
    return;
  }

  setLoading("regBtn", true);

  const formData = new FormData();
  formData.append("file", file);

  try {
    const response = await fetch("http://127.0.0.1:5000/register", {
      method: "POST",
      body: formData,
    });
    const data = await response.json();

    if (data.status === "registered") {
      renderResult(
        "regResult",
        "success",
        "✓",
        "Image Registered Successfully",
        "NEW",
        [
          { key: "status", value: data.status },
          { key: "ipfs cid", value: data.cid, type: "hash" },
          { key: "tx hash", value: data.tx_hash, type: "hash" },
          { key: "gas used", value: data.gas_used },
          { key: "latency", value: data.latency + "s" },
        ],
      );
      // CID intentionally not shown here — it is visible in the result card above
      showToast({
        titleClass: "ok",
        title: "Registration Successful",
        msg: "Your image has been hashed, uploaded to IPFS, and recorded on-chain.",
      });
    } else if (data.status === "duplicate") {
      const rows = [{ key: "message", value: data.message }];
      if (data.similarity != null) {
        rows.push({ key: "similarity", value: data.similarity, type: "bar" });
      }
      renderResult(
        "regResult",
        "warn",
        "⚠",
        "Duplicate Detected",
        "BLOCKED",
        rows,
      );
      showToast({
        titleClass: "fail",
        title: "Duplicate Detected",
        msg: data.message,
        score:
          data.similarity != null
            ? (data.similarity * 100).toFixed(1) + "%"
            : null,
        scoreClass: "fail",
      });
    } else {
      renderResult("regResult", "error", "✕", "Registration Failed", "ERROR", [
        { key: "error", value: data.error || "Unknown error" },
      ]);
      showToast({
        titleClass: "fail",
        title: "Error",
        msg: data.error || "Something went wrong.",
      });
    }
  } catch (err) {
    renderResult("regResult", "error", "✕", "Connection Error", "ERROR", [
      { key: "error", value: err.message },
    ]);
    showToast({
      titleClass: "fail",
      title: "Connection Error",
      msg: err.message,
    });
  } finally {
    setLoading("regBtn", false);
  }
}

// ── VERIFY ────────────────────────────────────────────────────
async function verifyImage() {
  const file = document.getElementById("verifyFile").files[0];
  if (!file) {
    alert("Please select an image first.");
    return;
  }

  setLoading("verBtn", true);

  const formData = new FormData();
  formData.append("file", file);

  try {
    const response = await fetch("http://127.0.0.1:5000/verify", {
      method: "POST",
      body: formData,
    });
    const data = await response.json();

    if (data.error) {
      renderResult("verResult", "error", "✕", "Verification Failed", "ERROR", [
        { key: "error", value: data.error },
      ]);
      showToast({ titleClass: "fail", title: "Error", msg: data.error });
      return;
    }

    const accepted = data.accepted;
    const similarity = data.similarity;
    const pct = Math.round(similarity * 100);

    const rows = [
      { key: "similarity", value: similarity, type: "bar" },
      { key: "accepted", value: accepted, type: "badge" },
      { key: "tx hash", value: data.tx_hash, type: "hash" },
      { key: "gas used", value: data.gas_used },
      { key: "latency", value: data.latency + "s" },
    ];

    if (accepted) {
      renderResult(
        "verResult",
        "error",
        "✕",
        "Match Found in Registry",
        "MATCH",
        rows,
      );
      showToast({
        titleClass: "fail",
        title: "Image Match Found",
        score: pct + "%",
        scoreClass: "fail",
        msg: `This image is ${pct}% similar to a registered work and has been flagged as a duplicate.`,
      });
    } else {
      renderResult(
        "verResult",
        "success",
        "✓",
        "No Match Found",
        "CLEAR",
        rows,
      );
      showToast({
        titleClass: "ok",
        title: "Image is Original",
        score: pct + "%",
        scoreClass: "ok",
        msg: `Similarity score is ${pct}% — below the threshold. This image is not a registered duplicate.`,
      });
    }
  } catch (err) {
    renderResult("verResult", "error", "✕", "Connection Error", "ERROR", [
      { key: "error", value: err.message },
    ]);
    showToast({
      titleClass: "fail",
      title: "Connection Error",
      msg: err.message,
    });
  } finally {
    setLoading("verBtn", false);
  }
}
