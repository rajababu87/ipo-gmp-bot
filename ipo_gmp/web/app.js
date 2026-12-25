(() => {
  "use strict";

  let selectedFile = null;
  let currentSessionId = null;
  let liveRecords = [];
  let liveCategory = "all";
  let liveStatus = "active";
  let liveLoaded = false;

  const $ = (id) => document.getElementById(id);

  // Tab navigation
  document.querySelectorAll(".tab-btn").forEach((btn) => {
    btn.addEventListener("click", () => {
      const target = btn.dataset.tab;
      document.querySelectorAll(".tab-btn").forEach((b) => {
        const active = b.dataset.tab === target;
        b.classList.toggle("active", active);
        b.setAttribute("aria-selected", String(active));
      });
      document.querySelectorAll(".tab-panel").forEach((p) => {
        p.classList.toggle("active", p.id === `panel-${target}`);
      });
      if (target === "live" && !liveLoaded) {
        fetchLiveGmp(false);
      }
    });
  });

  // Fetch health metadata (dataset sample count)
  fetch("/health")
    .then((r) => (r.ok ? r.json() : null))
    .then((data) => {
      if (data && data.training_samples) {
        $("model-sample-count").textContent = String(data.training_samples);
      }
    })
    .catch(() => {});

  // Check authentication status and show Sign Out button when enabled
  fetch("/api/me")
    .then((r) => (r.ok ? r.json() : null))
    .then((data) => {
      if (data && data.auth_enabled && data.authenticated) {
        $("auth-user").textContent = data.username || "";
        $("auth-controls").classList.remove("hidden");
      }
    })
    .catch(() => {});

  const logoutBtn = $("logout-btn");
  if (logoutBtn) {
    logoutBtn.addEventListener("click", async () => {
      await fetch("/api/logout", { method: "POST" }).catch(() => {});
      window.location.href = "/login";
    });
  }

  function handleUnauthorized(resp) {
    if (resp.status === 401) {
      window.location.href = "/login";
      return true;
    }
    return false;
  }

  // Dropzone & file selection
  const dropzone = $("dropzone");
  const fileInput = $("pdf-input");

  function setSelectedFile(file) {
    if (!file) return;
    selectedFile = file;
    const sizeMb = (file.size / (1024 * 1024)).toFixed(2);
    $("dropzone-title").textContent = file.name;
    $("dropzone-sub").textContent = `${sizeMb} MB · Ready to analyze locally`;
    $("predict-error").classList.add("hidden");
  }

  dropzone.addEventListener("click", () => fileInput.click());
  dropzone.addEventListener("keydown", (e) => {
    if (e.key === "Enter" || e.key === " ") {
      e.preventDefault();
      fileInput.click();
    }
  });
  fileInput.addEventListener("change", () => {
    if (fileInput.files && fileInput.files[0]) {
      setSelectedFile(fileInput.files[0]);
    }
  });

  ["dragenter", "dragover"].forEach((evt) => {
    dropzone.addEventListener(evt, (e) => {
      e.preventDefault();
      dropzone.classList.add("dragover");
    });
  });
  ["dragleave", "drop"].forEach((evt) => {
    dropzone.addEventListener(evt, (e) => {
      e.preventDefault();
      dropzone.classList.remove("dragover");
    });
  });
  dropzone.addEventListener("drop", (e) => {
    if (e.dataTransfer && e.dataTransfer.files && e.dataTransfer.files[0]) {
      setSelectedFile(e.dataTransfer.files[0]);
    }
  });

  // Formatting helpers
  function fmtRupee(val) {
    if (val === null || val === undefined) return "—";
    const num = Number(val);
    const formatted = Number.isInteger(num)
      ? num.toLocaleString("en-IN")
      : num.toLocaleString("en-IN", { maximumFractionDigits: 2 });
    return `₹${formatted}`;
  }

  function fmtPct(val) {
    if (val === null || val === undefined) return "—";
    const num = Number(val);
    const sign = num > 0 ? "+" : "";
    return `${sign}${num.toFixed(2)}%`;
  }

  function escapeHtml(str) {
    return String(str)
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;");
  }

  // Render prediction card
  function renderPrediction(data) {
    currentSessionId = data.session_id;
    $("result-area").classList.remove("hidden");

    $("res-category").textContent = data.category;
    $("res-confidence").textContent = `${data.confidence} confidence (${data.extracted_signals} signals)`;
    $("res-mode").textContent = data.used_subscription
      ? "Fundamentals + Subscription"
      : "Document Fundamentals";
    $("res-company").textContent = data.company_name;
    $("res-signal").textContent = data.signal_label;

    const pctEl = $("res-gmp-pct");
    pctEl.textContent = fmtPct(data.predicted_gmp_percent);
    pctEl.classList.remove("negative", "neutral");
    if (data.predicted_gmp_percent < 0) pctEl.classList.add("negative");
    else if (data.predicted_gmp_percent < 3) pctEl.classList.add("neutral");

    $("res-gmp-rs").textContent =
      data.predicted_gmp_rupees !== null
        ? `${data.predicted_gmp_rupees >= 0 ? "+" : ""}${fmtRupee(data.predicted_gmp_rupees)} / share`
        : "Add upper price band for ₹ GMP";

    $("res-price").textContent = fmtRupee(data.issue_price);
    $("res-est-listing").textContent = fmtRupee(data.est_listing_price);
    $("res-range").textContent = `${data.low_gmp_percent >= 0 ? "+" : ""}${data.low_gmp_percent.toFixed(1)}% to ${data.high_gmp_percent >= 0 ? "+" : ""}${data.high_gmp_percent.toFixed(1)}%`;
    $("res-lot-gain").textContent =
      data.est_gain_per_lot !== null
        ? `${data.est_gain_per_lot >= 0 ? "+" : "-"}${fmtRupee(Math.abs(data.est_gain_per_lot))}`
        : "—";

    // Sync refine inputs
    $("refine-price").value = data.issue_price !== null ? String(data.issue_price) : "";
    $("refine-sub").value =
      data.extracted && data.extracted.subscription_x !== null
        ? String(data.extracted.subscription_x)
        : "";

    // Extracted metrics list
    const ex = data.extracted || {};
    const pairs = [];
    if (ex.issue_size_cr !== null && ex.issue_size_cr !== undefined) {
      pairs.push(["Issue Size", `₹${Number(ex.issue_size_cr).toLocaleString("en-IN")} Cr`]);
    }
    if (ex.fresh_issue_ratio !== null && ex.fresh_issue_ratio !== undefined) {
      const fPct = Math.round(ex.fresh_issue_ratio * 100);
      pairs.push(["Fresh / OFS", `${fPct}% / ${100 - fPct}%`]);
    }
    if (ex.pe_ratio !== null && ex.pe_ratio !== undefined) {
      pairs.push(["P/E Ratio", `${ex.pe_ratio}x`]);
    }
    if (ex.industry_pe !== null && ex.industry_pe !== undefined) {
      pairs.push(["Peer Avg P/E", `${ex.industry_pe}x`]);
    }
    if (ex.eps !== null && ex.eps !== undefined) {
      pairs.push(["Basic EPS", `₹${ex.eps}`]);
    }
    if (ex.revenue_growth_pct !== null && ex.revenue_growth_pct !== undefined) {
      pairs.push(["Revenue Growth", `${ex.revenue_growth_pct >= 0 ? "+" : ""}${ex.revenue_growth_pct}%`]);
    }
    if (ex.pat_growth_pct !== null && ex.pat_growth_pct !== undefined) {
      pairs.push(["PAT Growth", `${ex.pat_growth_pct >= 0 ? "+" : ""}${ex.pat_growth_pct}%`]);
    }
    if (ex.pat_margin_pct !== null && ex.pat_margin_pct !== undefined) {
      pairs.push(["PAT Margin", `${ex.pat_margin_pct}%`]);
    }
    if (ex.ronw_pct !== null && ex.ronw_pct !== undefined) {
      pairs.push(["RoNW", `${ex.ronw_pct}%`]);
    }
    if (ex.debt_to_equity !== null && ex.debt_to_equity !== undefined) {
      pairs.push(["Debt / Equity", `${ex.debt_to_equity}x`]);
    }
    if (ex.subscription_x !== null && ex.subscription_x !== undefined) {
      pairs.push(["Subscription", `${ex.subscription_x}x`]);
    }
    if (ex.total_pages) {
      pairs.push(["PDF Scanned", `${ex.pages_scanned} / ${ex.total_pages} pages`]);
    }

    $("res-metrics").innerHTML = pairs
      .map(
        ([k, v]) =>
          `<div class="metric-item"><dt>${escapeHtml(k)}</dt><dd>${escapeHtml(v)}</dd></div>`
      )
      .join("");

    // Drivers
    const drivers = data.drivers || [];
    $("res-drivers").innerHTML = drivers.length
      ? drivers.map((d) => `<li>${escapeHtml(d)}</li>`).join("")
      : "<li>Insufficient fundamental fields to highlight drivers.</li>";

    // Warnings
    const warnBox = $("res-warnings");
    if (data.warnings && data.warnings.length) {
      warnBox.innerHTML = data.warnings.map((w) => `<div>${escapeHtml(w)}</div>`).join("");
      warnBox.classList.remove("hidden");
    } else {
      warnBox.classList.add("hidden");
    }
  }

  // Submit PDF prediction
  $("predict-form").addEventListener("submit", async (e) => {
    e.preventDefault();
    const errBox = $("predict-error");
    errBox.classList.add("hidden");

    if (!selectedFile) {
      errBox.textContent = "Please select or drop an IPO PDF document first.";
      errBox.classList.remove("hidden");
      return;
    }

    const submitBtn = $("predict-submit");
    const statusEl = $("predict-status");
    submitBtn.disabled = true;
    statusEl.textContent = "Extracting metrics & running local model…";

    const formData = new FormData();
    formData.append("file", selectedFile);
    const priceVal = $("input-price").value.trim();
    const subVal = $("input-sub").value.trim();
    if (priceVal) formData.append("price", priceVal);
    if (subVal) formData.append("subscription", subVal);

    try {
      const resp = await fetch("/api/predict", { method: "POST", body: formData });
      if (handleUnauthorized(resp)) return;
      const data = await resp.json();
      if (!resp.ok) {
        throw new Error(data.detail || "Prediction failed.");
      }
      renderPrediction(data);
      statusEl.textContent = "Done.";
    } catch (err) {
      errBox.textContent = err.message || "Unexpected error while predicting GMP.";
      errBox.classList.remove("hidden");
      statusEl.textContent = "";
    } finally {
      submitBtn.disabled = false;
    }
  });

  // Refine existing PDF prediction without re-uploading
  $("refine-btn").addEventListener("click", async () => {
    if (!currentSessionId) return;
    const btn = $("refine-btn");
    btn.disabled = true;

    const priceRaw = $("refine-price").value.trim();
    const subRaw = $("refine-sub").value.trim();

    try {
      const resp = await fetch("/api/refine", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          session_id: currentSessionId,
          price: priceRaw ? Number(priceRaw) : null,
          subscription: subRaw ? Number(subRaw) : null,
        }),
      });
      if (handleUnauthorized(resp)) return;
      const data = await resp.json();
      if (!resp.ok) throw new Error(data.detail || "Recalculation failed.");
      renderPrediction(data);
    } catch (err) {
      const errBox = $("predict-error");
      errBox.textContent = err.message;
      errBox.classList.remove("hidden");
    } finally {
      btn.disabled = false;
    }
  });

  // Live GMP Table logic
  function renderLiveTable() {
    const query = $("live-search").value.trim().toLowerCase();
    const filtered = liveRecords.filter((r) => !query || r.name.toLowerCase().includes(query));
    const tbody = $("live-tbody");

    if (!filtered.length) {
      tbody.innerHTML = '<tr><td colspan="8" class="empty-row">No matching IPOs for this filter.</td></tr>';
      return;
    }

    tbody.innerHTML = filtered
      .map((r) => {
        const pct = r.gmp_percent;
        let pctCls = "pct-flat";
        if (pct !== null && pct > 0) pctCls = "pct-pos";
        else if (pct !== null && pct < 0) pctCls = "pct-neg";

        const nameHtml = r.url
          ? `<a class="ipo-name" href="${escapeHtml(r.url)}" target="_blank" rel="noopener noreferrer">${escapeHtml(r.name)}</a>`
          : `<span class="ipo-name">${escapeHtml(r.name)}</span>`;

        return `
          <tr>
            <td class="ipo-cell">${nameHtml}<span class="board-badge">${escapeHtml(r.category)}</span></td>
            <td>${escapeHtml(r.status)}</td>
            <td class="num">${fmtRupee(r.issue_price)}</td>
            <td class="num">${fmtRupee(r.gmp)}</td>
            <td class="num"><span class="pct-badge ${pctCls}">${fmtPct(pct)}</span></td>
            <td class="num">${fmtRupee(r.est_listing_price)}</td>
            <td class="num">${r.subscription ? escapeHtml(r.subscription) : "—"}</td>
            <td>${r.dates_text ? escapeHtml(r.dates_text) : "—"}</td>
          </tr>
        `;
      })
      .join("");
  }

  async function fetchLiveGmp(forceRefresh) {
    const errBox = $("live-error");
    errBox.classList.add("hidden");
    $("live-refresh-btn").disabled = true;
    $("live-tbody").innerHTML = '<tr><td colspan="8" class="empty-row">Fetching live IPO GMP…</td></tr>';

    try {
      const qs = new URLSearchParams({
        category: liveCategory,
        status: liveStatus,
        refresh: forceRefresh ? "true" : "false",
      });
      const resp = await fetch(`/api/gmp?${qs.toString()}`);
      if (handleUnauthorized(resp)) return;
      const data = await resp.json();
      if (!resp.ok) throw new Error(data.detail || "Failed to load live GMP.");

      liveRecords = data.records || [];
      liveLoaded = true;
      $("live-subtitle").textContent = `Source: ${data.source_name} · Updated ${data.fetched_at} (${data.count} IPOs)`;
      renderLiveTable();
    } catch (err) {
      errBox.textContent = err.message;
      errBox.classList.remove("hidden");
      $("live-tbody").innerHTML = '<tr><td colspan="8" class="empty-row">Unable to load live data.</td></tr>';
    } finally {
      $("live-refresh-btn").disabled = false;
    }
  }

  document.querySelectorAll("[data-cat]").forEach((btn) => {
    btn.addEventListener("click", () => {
      liveCategory = btn.dataset.cat;
      document.querySelectorAll("[data-cat]").forEach((b) => b.classList.toggle("active", b === btn));
      fetchLiveGmp(false);
    });
  });

  document.querySelectorAll("[data-status]").forEach((btn) => {
    btn.addEventListener("click", () => {
      liveStatus = btn.dataset.status;
      document.querySelectorAll("[data-status]").forEach((b) => b.classList.toggle("active", b === btn));
      fetchLiveGmp(false);
    });
  });

  $("live-search").addEventListener("input", renderLiveTable);
  $("live-refresh-btn").addEventListener("click", () => fetchLiveGmp(true));
})();
