/* HireShield AI — Frontend Controller & Faint Network Canvas */

let breakdownChartInstance = null;
let modelCompareChartInstance = null;
let demoPresets = [];

document.addEventListener("DOMContentLoaded", () => {
  initFaintNetworkCanvas();
  initTabNavigation();
  initFormControls();
  loadPresetsAndInitialDemo();
  loadHistory();
  loadModelMetrics();
});

/* ---------------- Faint Constellation Network Background ---------------- */
function initFaintNetworkCanvas() {
  const canvas = document.getElementById("networkBg");
  if (!canvas) return;
  const ctx = canvas.getContext("2d");
  let width = (canvas.width = window.innerWidth);
  let height = (canvas.height = window.innerHeight);

  const nodeCount = Math.min(48, Math.max(24, Math.floor((width * height) / 36000)));
  const nodes = Array.from({ length: nodeCount }, () => ({
    x: Math.random() * width,
    y: Math.random() * height,
    vx: (Math.random() - 0.5) * 0.28,
    vy: (Math.random() - 0.5) * 0.28,
    r: 1.8 + Math.random() * 1.8,
  }));

  window.addEventListener("resize", () => {
    width = canvas.width = window.innerWidth;
    height = canvas.height = window.innerHeight;
  });

  function draw() {
    ctx.clearRect(0, 0, width, height);
    for (let i = 0; i < nodes.length; i++) {
      const a = nodes[i];
      a.x += a.vx;
      a.y += a.vy;
      if (a.x < 0 || a.x > width) a.vx *= -1;
      if (a.y < 0 || a.y > height) a.vy *= -1;

      for (let j = i + 1; j < nodes.length; j++) {
        const b = nodes[j];
        const dx = a.x - b.x;
        const dy = a.y - b.y;
        const dist = Math.hypot(dx, dy);
        if (dist < 155) {
          const alpha = (1 - dist / 155) * 0.11;
          ctx.strokeStyle = `rgba(98, 108, 224, ${alpha.toFixed(3)})`;
          ctx.lineWidth = 1;
          ctx.beginPath();
          ctx.moveTo(a.x, a.y);
          ctx.lineTo(b.x, b.y);
          ctx.stroke();
        }
      }

      ctx.fillStyle = "rgba(116, 122, 232, 0.20)";
      ctx.beginPath();
      ctx.arc(a.x, a.y, a.r, 0, Math.PI * 2);
      ctx.fill();
    }
    requestAnimationFrame(draw);
  }
  draw();
}

/* ---------------- Tab Navigation ---------------- */
function initTabNavigation() {
  const btns = document.querySelectorAll(".nav-tab-btn");
  btns.forEach((btn) => {
    btn.addEventListener("click", () => switchTab(btn.dataset.tab));
  });
}

function switchTab(tabName) {
  document.querySelectorAll(".nav-tab-btn").forEach((b) => {
    b.classList.toggle("active", b.dataset.tab === tabName);
  });
  document.querySelectorAll(".tab-panel").forEach((panel) => {
    panel.classList.toggle("d-none", panel.id !== `tab-${tabName}`);
  });
  if (tabName === "history") loadHistory();
  if (tabName === "metrics") loadModelMetrics();
}

/* ---------------- Form & Presets ---------------- */
function initFormControls() {
  const descEl = document.getElementById("jobDescription");
  const counterEl = document.getElementById("charCounter");
  const formEl = document.getElementById("analyzeForm");
  const clearBtn = document.getElementById("clearFormBtn");
  const refreshHistBtn = document.getElementById("refreshHistoryBtn");

  descEl.addEventListener("input", () => {
    counterEl.textContent = `${descEl.value.length} chars`;
  });

  clearBtn.addEventListener("click", () => {
    formEl.reset();
    counterEl.textContent = "0 chars";
    document.querySelectorAll(".preset-btn").forEach((b) => b.classList.remove("active"));
    hideFormError();
    resetPipelineSteps();
  });

  formEl.addEventListener("submit", async (e) => {
    e.preventDefault();
    await runAnalysis();
  });

  refreshHistBtn.addEventListener("click", loadHistory);
}

async function loadPresetsAndInitialDemo() {
  try {
    const res = await fetch("/api/samples");
    const data = await res.json();
    demoPresets = data.samples || [];
    const container = document.getElementById("presetButtons");
    container.innerHTML = "";

    demoPresets.forEach((preset, idx) => {
      const btn = document.createElement("button");
      btn.type = "button";
      btn.className = `preset-btn preset-${preset.badge}`;
      btn.textContent = preset.label;
      btn.addEventListener("click", () => applyPreset(preset, btn));
      container.appendChild(btn);

      if (idx === 0) {
        // Populate first illustrative scenario so the demo opens ready for presentation
        fillForm(preset);
        btn.classList.add("active");
      }
    });

    if (demoPresets.length > 0) {
      await runAnalysis(true);
    }
  } catch (err) {
    console.error("Failed to load presets:", err);
  }
}

function fillForm(data) {
  document.getElementById("jobTitle").value = data.job_title || "";
  document.getElementById("companyName").value = data.company_name || "";
  document.getElementById("recruiterEmail").value = data.recruiter_email || "";
  document.getElementById("companyWebsite").value = data.company_website || "";
  document.getElementById("salaryOffered").value = data.salary_offered || "";
  const descEl = document.getElementById("jobDescription");
  descEl.value = data.job_description || "";
  document.getElementById("charCounter").textContent = `${descEl.value.length} chars`;
}

async function applyPreset(preset, btnEl) {
  document.querySelectorAll(".preset-btn").forEach((b) => b.classList.remove("active"));
  if (btnEl) btnEl.classList.add("active");
  fillForm(preset);
  await runAnalysis();
}

function showFormError(msg) {
  const box = document.getElementById("formErrorBox");
  box.textContent = msg;
  box.classList.remove("d-none");
}

function hideFormError() {
  document.getElementById("formErrorBox").classList.add("d-none");
}

/* ---------------- 7-Stage Pipeline Animation ---------------- */
function resetPipelineSteps() {
  document.querySelectorAll(".p-step").forEach((s) => s.classList.remove("active", "done"));
  document.getElementById("pipelineStatusChip").innerHTML = `<span class="pulse-dot"></span> Ready for Verification`;
}

async function animatePipeline(fast = false) {
  const steps = Array.from(document.querySelectorAll(".p-step"));
  steps.forEach((s) => s.classList.remove("active", "done"));
  const chip = document.getElementById("pipelineStatusChip");
  chip.innerHTML = `<span class="pulse-dot"></span> Running 7-Stage NLP Pipeline...`;

  const delay = fast ? 35 : 95;
  for (let i = 0; i < steps.length; i++) {
    steps[i].classList.add("active");
    await new Promise((r) => setTimeout(r, delay));
    steps[i].classList.remove("active");
    steps[i].classList.add("done");
  }
  chip.innerHTML = `<i class="bi bi-check-circle-fill text-success"></i> Analysis Complete`;
}

/* ---------------- Run Live Analysis ---------------- */
async function runAnalysis(isInitial = false) {
  hideFormError();
  const payload = {
    job_title: document.getElementById("jobTitle").value.trim(),
    company_name: document.getElementById("companyName").value.trim(),
    recruiter_email: document.getElementById("recruiterEmail").value.trim(),
    company_website: document.getElementById("companyWebsite").value.trim(),
    salary_offered: document.getElementById("salaryOffered").value.trim(),
    job_description: document.getElementById("jobDescription").value.trim(),
  };

  if (payload.job_description.length < 15) {
    showFormError("Please enter a job description of at least 15 characters.");
    return;
  }

  const btn = document.getElementById("analyzeBtn");
  btn.disabled = true;
  btn.innerHTML = `<span class="spinner-border spinner-border-sm me-2"></span> Analysing...`;

  try {
    const [res] = await Promise.all([
      fetch("/api/analyze", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(payload),
      }),
      animatePipeline(isInitial),
    ]);

    const report = await res.json();
    if (!res.ok) {
      showFormError(report.error || "Analysis failed.");
      return;
    }

    renderReport(report);
    loadHistory();
  } catch (err) {
    showFormError("Unable to reach HireShield AI backend server.");
    console.error(err);
  } finally {
    btn.disabled = false;
    btn.innerHTML = `<i class="bi bi-search-heart me-1"></i> Analyse Job Opportunity`;
  }
}

/* ---------------- Render Explainable Risk Report ---------------- */
function renderReport(report) {
  document.getElementById("emptyReportState").classList.add("d-none");
  document.getElementById("reportContainer").classList.remove("d-none");

  const score = Number(report.risk_score || 0);
  const category = report.risk_category || "LOW RISK";

  // 1. Radial Gauge & Category Badge
  const circle = document.getElementById("gaugeFillCircle");
  const circumference = 2 * Math.PI * 74; // ~465
  const offset = circumference - (score / 100) * circumference;

  let strokeColor = "#10b981";
  let badgeClass = "risk-low";
  if (category === "HIGH RISK") {
    strokeColor = "#ef4444";
    badgeClass = "risk-high";
  } else if (category === "MEDIUM RISK") {
    strokeColor = "#f59e0b";
    badgeClass = "risk-medium";
  }

  circle.style.stroke = strokeColor;
  circle.style.strokeDasharray = circumference.toFixed(1);
  requestAnimationFrame(() => {
    circle.style.strokeDashoffset = offset.toFixed(1);
  });

  animateCountUp("riskScoreValue", score);
  const badgeEl = document.getElementById("riskCategoryBadge");
  badgeEl.className = `risk-badge mx-auto mb-2 ${badgeClass}`;
  badgeEl.textContent = category;

  document.getElementById("lrProbVal").textContent = `${report.candidate_probabilities?.logistic_regression ?? report.ml_probability}%`;
  document.getElementById("rfProbVal").textContent = `${report.candidate_probabilities?.random_forest ?? report.ml_probability}%`;
  document.getElementById("reportMetaLabel").textContent = report.created_at ? `Saved: ${report.created_at}` : "Live Analysis";

  // 2. Pipeline step tooltips
  if (Array.isArray(report.pipeline_trace)) {
    report.pipeline_trace.forEach((step) => {
      const el = document.querySelector(`.p-step[data-stage="${step.stage}"]`);
      if (el) {
        el.title = step.detail;
        el.classList.add("done");
      }
    });
  }

  // 3. Signal Breakdown Chart (Chart.js)
  renderBreakdownChart(report.signal_breakdown || {});

  // 4. Top NLP Evidence Chips
  const nlpChips = document.getElementById("nlpEvidenceChips");
  nlpChips.innerHTML = "";
  const evidence = report.nlp_evidence || [];
  if (evidence.length === 0) {
    nlpChips.innerHTML = `<span class="small text-muted">No high-risk TF-IDF n-grams detected.</span>`;
  } else {
    evidence.forEach((item) => {
      const span = document.createElement("span");
      span.className = "nlp-chip";
      span.textContent = `${item.term} (+${item.contribution})`;
      nlpChips.appendChild(span);
    });
  }

  // 5. AI Explanation & Recommendations
  document.getElementById("aiExplanationText").textContent = report.explanation || "";
  const recList = document.getElementById("recommendationList");
  recList.innerHTML = "";
  (report.recommendation || []).forEach((rec) => {
    const li = document.createElement("li");
    li.className = "mb-1";
    li.textContent = rec;
    recList.appendChild(li);
  });

  // 6. Warning Signals List
  const signalsList = document.getElementById("warningSignalsList");
  signalsList.innerHTML = "";
  const signals = report.warning_signals || [];
  document.getElementById("signalCountBadge").textContent = `${signals.length} signal${signals.length === 1 ? "" : "s"}`;

  if (signals.length === 0) {
    signalsList.innerHTML = `
      <div class="signal-item sev-low d-flex align-items-center gap-3">
        <i class="bi bi-shield-check fs-4 text-success"></i>
        <div>
          <div class="fw-bold small">No Explicit Fraud Warning Signals Triggered</div>
          <div class="small text-muted">Recruiter metadata, compensation claims, and language match normal hiring patterns.</div>
        </div>
      </div>`;
  } else {
    signals.forEach((sig) => {
      const div = document.createElement("div");
      div.className = `signal-item sev-${sig.severity || "medium"}`;
      const evidHtml = (sig.evidence || [])
        .map((e) => `<span class="evidence-pill">${escapeHtml(e)}</span>`)
        .join(" ");
      div.innerHTML = `
        <div class="d-flex flex-wrap align-items-center justify-content-between gap-2 mb-1">
          <span class="fw-bold small text-navy">${escapeHtml(sig.title)}</span>
          <span class="badge rounded-pill text-bg-light border small">${escapeHtml(sig.category)}</span>
        </div>
        <div class="small text-muted mb-2">${escapeHtml(sig.detail)}</div>
        <div class="d-flex flex-wrap gap-1">${evidHtml}</div>
      `;
      signalsList.appendChild(div);
    });
  }

  // 7. Highlighted Job Description
  document.getElementById("highlightedDescription").innerHTML = buildHighlightedHtml(
    report.job_description || "",
    report.highlighted_spans || []
  );
}

function animateCountUp(elementId, target) {
  const el = document.getElementById(elementId);
  const start = 0;
  const duration = 550;
  const startTime = performance.now();
  function step(now) {
    const progress = Math.min(1, (now - startTime) / duration);
    const val = Math.round(start + (target - start) * progress);
    el.textContent = val;
    if (progress < 1) requestAnimationFrame(step);
  }
  requestAnimationFrame(step);
}

function renderBreakdownChart(breakdown) {
  const ctx = document.getElementById("breakdownChart").getContext("2d");
  if (breakdownChartInstance) breakdownChartInstance.destroy();

  const values = [
    breakdown.nlp_model || 0,
    breakdown.keyword_signals || 0,
    breakdown.recruiter_trust || 0,
    breakdown.salary_realism || 0,
  ];
  const colors = values.map((v) => (v >= 65 ? "rgba(239, 68, 68, 0.78)" : v >= 35 ? "rgba(245, 158, 11, 0.78)" : "rgba(16, 185, 129, 0.78)"));

  breakdownChartInstance = new Chart(ctx, {
    type: "bar",
    data: {
      labels: ["NLP ML Model", "Keyword Patterns", "Recruiter Risk", "Salary Anomaly"],
      datasets: [
        {
          label: "Risk Contribution (%)",
          data: values,
          backgroundColor: colors,
          borderRadius: 8,
          barThickness: 22,
        },
      ],
    },
    options: {
      indexAxis: "y",
      responsive: true,
      maintainAspectRatio: false,
      scales: {
        x: { min: 0, max: 100, grid: { color: "rgba(114, 126, 200, 0.1)" } },
        y: { grid: { display: false } },
      },
      plugins: { legend: { display: false } },
    },
  });
}

function buildHighlightedHtml(rawText, spans) {
  if (!spans || spans.length === 0) return escapeHtml(rawText);

  // Deduplicate phrases longest-first so nested matches don't clash
  const uniqueMap = new Map();
  spans.forEach((s) => {
    if (s.phrase && s.phrase.trim().length > 2) {
      uniqueMap.set(s.phrase.toLowerCase(), s);
    }
  });
  const sortedPhrases = Array.from(uniqueMap.values()).sort((a, b) => b.phrase.length - a.phrase.length);
  if (sortedPhrases.length === 0) return escapeHtml(rawText);

  const escapedRegexes = sortedPhrases.map((s) => s.phrase.replace(/[.*+?^${}()|[\]\\]/g, "\\$&"));
  const combinedRegex = new RegExp(`(${escapedRegexes.join("|")})`, "gi");

  let result = "";
  let lastIdx = 0;
  let match;
  while ((match = combinedRegex.exec(rawText)) !== null) {
    result += escapeHtml(rawText.slice(lastIdx, match.index));
    const matchedText = match[0];
    const meta = uniqueMap.get(matchedText.toLowerCase()) || { category: "Warning", reason: "Suspicious phrase" };
    result += `<mark class="fraud-mark" title="${escapeHtml(meta.category + ": " + meta.reason)}">${escapeHtml(matchedText)}</mark>`;
    lastIdx = combinedRegex.lastIndex;
  }
  result += escapeHtml(rawText.slice(lastIdx));
  return result;
}

/* ---------------- ML Pipeline & Metrics Tab ---------------- */
async function loadModelMetrics() {
  try {
    const res = await fetch("/api/model-metrics");
    const m = await res.json();

    document.getElementById("mDatasetTotal").textContent = m.dataset_total;
    document.getElementById("mDatasetSplit").textContent = `${m.fraud_count} Fraud / ${m.legit_count} Legit`;
    document.getElementById("mVocabSize").textContent = m.tfidf_vocab_size;
    document.getElementById("mSelectedModel").textContent = m.selected_model;
    document.getElementById("cmModelTitle").textContent = m.selected_model;

    const selectedStats = m.candidates[m.selected_model];
    document.getElementById("mBestF1").textContent = `${selectedStats.f1_score}%`;
    document.getElementById("mTestSizeLabel").textContent = `Held-out Test Set (${m.test_size} postings)`;

    // Model Comparison Chart
    const lr = m.candidates["Logistic Regression"];
    const rf = m.candidates["Random Forest"];
    const ctx = document.getElementById("modelCompareChart").getContext("2d");
    if (modelCompareChartInstance) modelCompareChartInstance.destroy();

    modelCompareChartInstance = new Chart(ctx, {
      type: "bar",
      data: {
        labels: ["Accuracy", "Precision", "Recall", "F1-Score"],
        datasets: [
          {
            label: "Logistic Regression",
            data: [lr.accuracy, lr.precision, lr.recall, lr.f1_score],
            backgroundColor: "rgba(91, 99, 245, 0.82)",
            borderRadius: 8,
          },
          {
            label: "Random Forest",
            data: [rf.accuracy, rf.precision, rf.recall, rf.f1_score],
            backgroundColor: "rgba(16, 185, 129, 0.78)",
            borderRadius: 8,
          },
        ],
      },
      options: {
        responsive: true,
        maintainAspectRatio: false,
        scales: {
          y: { min: 0, max: 100, grid: { color: "rgba(114, 126, 200, 0.1)" } },
          x: { grid: { display: false } },
        },
      },
    });

    // Confusion Matrix
    const cm = selectedStats.confusion_matrix;
    document.getElementById("confusionMatrixGrid").innerHTML = `
      <div class="cm-cell cm-good">
        <div class="cm-num">${cm.tn}</div>
        <div class="cm-lbl">True Legitimate (TN)</div>
      </div>
      <div class="cm-cell cm-err">
        <div class="cm-num">${cm.fp}</div>
        <div class="cm-lbl">False Alarm (FP)</div>
      </div>
      <div class="cm-cell cm-err">
        <div class="cm-num">${cm.fn}</div>
        <div class="cm-lbl">Missed Fraud (FN)</div>
      </div>
      <div class="cm-cell cm-good">
        <div class="cm-num">${cm.tp}</div>
        <div class="cm-lbl">True Fraud Caught (TP)</div>
      </div>
    `;

    // Top Fraud vs Legit Terms
    const fraudWrap = document.getElementById("topFraudTerms");
    fraudWrap.innerHTML = "";
    (m.top_fraud_terms || []).forEach((t) => {
      const span = document.createElement("span");
      span.className = "term-pill fraud";
      span.textContent = `${t.term} (${t.weight})`;
      fraudWrap.appendChild(span);
    });

    const legitWrap = document.getElementById("topLegitTerms");
    legitWrap.innerHTML = "";
    (m.top_legit_terms || []).forEach((t) => {
      const span = document.createElement("span");
      span.className = "term-pill legit";
      span.textContent = `${t.term} (${t.weight})`;
      legitWrap.appendChild(span);
    });
  } catch (err) {
    console.error("Failed to load model metrics:", err);
  }
}

/* ---------------- Analysis History Tab ---------------- */
async function loadHistory() {
  try {
    const res = await fetch("/api/history");
    const data = await res.json();
    const stats = data.stats || {};

    document.getElementById("historyBadge").textContent = stats.total || 0;
    document.getElementById("hTotal").textContent = stats.total || 0;
    document.getElementById("hHigh").textContent = stats.high_count || 0;
    document.getElementById("hMedium").textContent = stats.medium_count || 0;
    document.getElementById("hLow").textContent = stats.low_count || 0;

    const tbody = document.getElementById("historyTableBody");
    tbody.innerHTML = "";
    const items = data.items || [];

    if (items.length === 0) {
      tbody.innerHTML = `<tr><td colspan="7" class="text-center text-muted py-4">No job analyses recorded yet.</td></tr>`;
      return;
    }

    items.forEach((row) => {
      const tr = document.createElement("tr");
      let badgeCls = "risk-low";
      if (row.risk_category === "HIGH RISK") badgeCls = "risk-high";
      else if (row.risk_category === "MEDIUM RISK") badgeCls = "risk-medium";

      tr.innerHTML = `
        <td>
          <div class="fw-semibold text-navy">${escapeHtml(row.job_title)}</div>
          <div class="small text-muted">${escapeHtml(row.company_name)}</div>
        </td>
        <td class="small">${escapeHtml(row.recruiter_email || "—")}</td>
        <td class="small">${escapeHtml(row.salary_offered || "—")}</td>
        <td><span class="score-pill ${badgeCls}">${row.risk_score}/100</span></td>
        <td><span class="risk-badge ${badgeCls}" style="font-size:0.68rem;padding:0.2rem 0.55rem;">${row.risk_category}</span></td>
        <td class="small text-muted">${escapeHtml(row.created_at)}</td>
        <td class="text-end">
          <button class="btn btn-sm btn-light-soft me-1 view-hist-btn" title="Open full report">
            <i class="bi bi-eye"></i> Inspect
          </button>
          <button class="btn btn-sm btn-outline-danger del-hist-btn" title="Delete record">
            <i class="bi bi-trash"></i>
          </button>
        </td>
      `;

      tr.querySelector(".view-hist-btn").addEventListener("click", () => inspectHistoryRecord(row.id));
      tr.querySelector(".del-hist-btn").addEventListener("click", () => deleteHistoryRecord(row.id));
      tbody.appendChild(tr);
    });
  } catch (err) {
    console.error("Failed to load history:", err);
  }
}

async function inspectHistoryRecord(id) {
  try {
    const res = await fetch(`/api/history/${id}`);
    if (!res.ok) return;
    const report = await res.json();
    fillForm(report);
    renderReport(report);
    switchTab("analyzer");
    window.scrollTo({ top: 0, behavior: "smooth" });
  } catch (err) {
    console.error("Failed to inspect record:", err);
  }
}

async function deleteHistoryRecord(id) {
  try {
    const res = await fetch(`/api/history/${id}`, { method: "DELETE" });
    if (res.ok) loadHistory();
  } catch (err) {
    console.error("Failed to delete record:", err);
  }
}

function escapeHtml(str) {
  return String(str)
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;")
    .replace(/'/g, "&#39;");
}
