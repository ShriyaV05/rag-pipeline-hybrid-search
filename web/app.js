/* Nexora Hybrid RAG Studio — Frontend Controller (zero external dependencies) */

const state = {
  selectedMode: "hybrid_rerank",
  currentStatus: null,
  activeSources: [],
  toastTimer: null,
};

const MODE_LABELS = {
  dense: "Dense",
  bm25: "BM25",
  hybrid: "Hybrid (RRF)",
  hybrid_rerank: "Hybrid + Rerank",
};

const MODE_COLORS = {
  dense: "#6366f1",
  bm25: "#0ea5e9",
  hybrid: "#f59e0b",
  hybrid_rerank: "#10b981",
};

function escapeHtml(text) {
  const div = document.createElement("div");
  div.textContent = text ?? "";
  return div.innerHTML;
}

function formatBytes(bytes) {
  if (bytes < 1024) return `${bytes} B`;
  if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(1)} KB`;
  return `${(bytes / (1024 * 1024)).toFixed(2)} MB`;
}

function showToast(message, kind = "info") {
  const el = document.getElementById("global-toast");
  el.textContent = message;
  el.className = `toast ${kind}`;
  clearTimeout(state.toastTimer);
  state.toastTimer = setTimeout(() => el.classList.add("hidden"), 4200);
}

function setBanner(id, message, kind = "warn") {
  const el = document.getElementById(id);
  if (!message) {
    el.className = "alert-banner hidden";
    el.textContent = "";
    return;
  }
  el.textContent = message;
  el.className = `alert-banner ${kind}`;
}

async function apiFetch(url, options = {}) {
  const res = await fetch(url, options);
  const contentType = res.headers.get("content-type") || "";
  const data = contentType.includes("application/json") ? await res.json() : await res.text();
  if (!res.ok) {
    const detail = typeof data === "object" && data !== null
      ? (typeof data.detail === "string" ? data.detail : JSON.stringify(data.detail))
      : String(data);
    throw new Error(detail || `HTTP ${res.status}`);
  }
  return data;
}

/* ---------------- Tab Navigation ---------------- */
function switchTab(tabName) {
  document.querySelectorAll(".nav-btn").forEach((btn) => {
    btn.classList.toggle("active", btn.dataset.tab === tabName);
  });
  document.querySelectorAll(".tab-panel").forEach((panel) => {
    panel.classList.toggle("active", panel.id === `tab-${tabName}`);
  });
  if (tabName === "evaluation") {
    loadLatestEvaluation();
  }
}

/* ---------------- Status & Documents ---------------- */
function renderStatus(status) {
  state.currentStatus = status;

  const dot = document.getElementById("sidebar-status-dot");
  const label = document.getElementById("sidebar-status-label");
  dot.className = "status-dot";

  if (status.status === "ready" && status.index_ready) {
    dot.classList.add("ready");
    label.textContent = "Index Ready";
    setBanner("chat-warning-banner", "");
  } else if (status.status === "needs_ingest" || status.status === "ingested") {
    dot.classList.add("warn");
    label.textContent = status.status === "needs_ingest" ? "Needs Re-Ingest" : "Needs Index Build";
    setBanner(
      "chat-warning-banner",
      "Documents changed or index is not up to date. Open the Documents tab to run Ingest Documents and Build Index.",
      "warn"
    );
  } else {
    dot.classList.add("error");
    label.textContent = status.last_error ? "Setup Needed" : "Not Indexed";
    setBanner(
      "chat-warning-banner",
      status.last_error || "No indexed documents found yet. Go to Documents to ingest and index your files.",
      status.last_error ? "error" : "warn"
    );
  }

  document.getElementById("stat-docs").textContent = `${status.ingested_document_count}/${status.document_count}`;
  document.getElementById("nav-doc-count").textContent = String(status.document_count);
  document.getElementById("stat-chunks").textContent = String(status.chunk_count);
  document.getElementById("stat-vectors").textContent = String(status.vector_count);
  document.getElementById("stat-bm25").textContent = String(status.bm25_count);

  const chips = document.getElementById("backend-chips");
  const b = status.backends || {};
  chips.innerHTML = [
    `store: ${b.vector_store || "-"}`,
    `embed: ${(b.embedding || "-").split(":")[0]}`,
    `rerank: ${(b.reranker || "-").split(":")[0]}`,
    `llm: ${(b.llm || "-").split(":")[0]}`,
  ]
    .map((txt) => `<span class="backend-chip">${escapeHtml(txt)}</span>`)
    .join("");

  // Pipeline stepper states
  const stepUpload = document.getElementById("step-upload");
  const stepIngest = document.getElementById("step-ingest");
  const stepIndex = document.getElementById("step-index");

  stepUpload.className = status.document_count > 0 ? "step-item done" : "step-item active";
  document.getElementById("step-upload-meta").textContent = `${status.document_count} file(s) in data/`;

  stepIngest.className =
    status.chunk_count > 0 && status.status !== "needs_ingest" ? "step-item done" : "step-item active";
  document.getElementById("step-ingest-meta").textContent =
    status.chunk_count > 0 ? `${status.chunk_count} chunk(s) extracted` : "Run Ingest Documents";

  stepIndex.className = status.index_ready ? "step-item done" : "step-item";
  document.getElementById("step-index-meta").textContent = status.index_ready
    ? `${status.vector_count} vectors & BM25 ready`
    : "Run Build Index";

  renderDocumentsTable(status.documents || []);
  updateSourceFilterDropdown(status.documents || []);
}

function updateSourceFilterDropdown(docs) {
  const select = document.getElementById("chat-source-filter");
  const current = select.value;
  select.innerHTML = `<option value="">All Documents</option>` +
    docs.map((d) => `<option value="${escapeHtml(d.filename)}">${escapeHtml(d.filename)}</option>`).join("");
  if (docs.some((d) => d.filename === current)) {
    select.value = current;
  }
}

function renderDocumentsTable(docs) {
  const tbody = document.getElementById("documents-tbody");
  document.getElementById("doc-table-summary").textContent = `${docs.length} file(s)`;
  if (!docs.length) {
    tbody.innerHTML = `<tr><td colspan="6" class="table-empty">No supported documents found in <code>data/</code>. Upload files above.</td></tr>`;
    return;
  }

  tbody.innerHTML = docs
    .map((doc) => {
      const statusBadge = doc.ingested
        ? `<span class="badge badge-ok">Ingested</span>`
        : `<span class="badge badge-warn">Pending</span>`;
      return `
        <tr>
          <td><strong>${escapeHtml(doc.filename)}</strong></td>
          <td><span class="badge badge-blue">${escapeHtml(doc.doc_type.toUpperCase())}</span></td>
          <td>${formatBytes(doc.size_bytes)}</td>
          <td>${doc.chunk_count}</td>
          <td>${statusBadge}</td>
          <td><button class="btn-danger-ghost" data-delete="${escapeHtml(doc.filename)}">Delete</button></td>
        </tr>
      `;
    })
    .join("");

  tbody.querySelectorAll("[data-delete]").forEach((btn) => {
    btn.addEventListener("click", () => deleteDocument(btn.dataset.delete));
  });
}

async function refreshStatus() {
  try {
    const status = await apiFetch("/api/status");
    renderStatus(status);
  } catch (err) {
    showToast(`Failed to load status: ${err.message}`, "error");
  }
}

async function uploadFiles(fileList) {
  if (!fileList || !fileList.length) return;
  const formData = new FormData();
  for (const file of fileList) {
    formData.append("files", file);
  }
  setBanner("doc-alert", `Uploading ${fileList.length} file(s)...`, "warn");
  try {
    const res = await apiFetch("/api/documents/upload", {
      method: "POST",
      body: formData,
    });
    const names = res.uploaded.map((f) => f.filename).join(", ");
    let msg = `Uploaded: ${names}. Click "Ingest Documents" then "Build Index" to make them searchable.`;
    if (res.errors && res.errors.length) {
      msg += ` Skipped: ${res.errors.map((e) => `${e.filename} (${e.error})`).join("; ")}`;
    }
    setBanner("doc-alert", msg, res.errors && res.errors.length ? "warn" : "success");
    showToast(`Uploaded ${res.uploaded.length} document(s).`, "success");
    renderStatus(res.status);
  } catch (err) {
    setBanner("doc-alert", `Upload failed: ${err.message}`, "error");
    showToast(`Upload failed: ${err.message}`, "error");
  }
}

async function deleteDocument(filename) {
  try {
    const res = await apiFetch(`/api/documents/${encodeURIComponent(filename)}`, {
      method: "DELETE",
    });
    setBanner("doc-alert", `Deleted ${filename}. Re-run Ingest & Build Index to update search results.`, "warn");
    showToast(`Deleted ${filename}.`, "info");
    renderStatus(res.status);
  } catch (err) {
    setBanner("doc-alert", `Delete failed: ${err.message}`, "error");
  }
}

async function runIngest() {
  const btn = document.getElementById("btn-ingest");
  btn.disabled = true;
  btn.textContent = "Ingesting...";
  setBanner("doc-alert", "Parsing and chunking documents...", "warn");
  try {
    const res = await apiFetch("/api/ingest", { method: "POST" });
    setBanner(
      "doc-alert",
      `Ingested ${res.document_count} document(s) into ${res.chunk_count} chunks in ${res.duration_ms} ms. Next, click "Build Index".`,
      "success"
    );
    showToast(`Ingested ${res.chunk_count} chunks.`, "success");
    renderStatus(res.status);
  } catch (err) {
    setBanner("doc-alert", `Ingestion error: ${err.message}`, "error");
    showToast(`Ingestion failed: ${err.message}`, "error");
  } finally {
    btn.disabled = false;
    btn.textContent = "Ingest Documents";
  }
}

async function runIndex() {
  const btn = document.getElementById("btn-index");
  btn.disabled = true;
  btn.textContent = "Indexing...";
  setBanner("doc-alert", "Generating embeddings and rebuilding vector + BM25 indexes...", "warn");
  try {
    const res = await apiFetch("/api/index", { method: "POST" });
    setBanner(
      "doc-alert",
      `Indexed ${res.indexed_chunks} chunks into ${res.vector_backend} (${res.embedding_backend}, dim=${res.embedding_dim}) + BM25 in ${res.duration_ms} ms.`,
      "success"
    );
    showToast(`Index ready (${res.indexed_chunks} chunks).`, "success");
    renderStatus(res.status);
  } catch (err) {
    setBanner("doc-alert", `Indexing error: ${err.message}`, "error");
    showToast(`Indexing failed: ${err.message}`, "error");
  } finally {
    btn.disabled = false;
    btn.textContent = "Build Index";
  }
}

/* ---------------- Chat & Citations ---------------- */
function formatAnswerWithCitations(answerText, validMarkers, invalidMarkers) {
  const safe = escapeHtml(answerText);
  const validSet = new Set(validMarkers || []);
  const invalidSet = new Set(invalidMarkers || []);
  return safe.replace(/\[(\d+)\]/g, (match, numStr) => {
    const num = Number(numStr);
    if (validSet.has(num)) {
      return `<button type="button" class="cite-chip" data-cite="${num}" title="Inspect source [${num}]">[${num}]</button>`;
    }
    if (invalidSet.has(num)) {
      return `<span class="cite-chip invalid" title="Invalid citation marker">[${num}]</span>`;
    }
    return match;
  });
}

function renderSourcesPanel(contexts, validMarkers = [], highlightMarker = null) {
  const panel = document.getElementById("sources-panel");
  document.getElementById("sources-count").textContent = `${contexts.length} chunk(s)`;
  state.activeSources = contexts;

  if (!contexts.length) {
    panel.innerHTML = `<div class="sources-placeholder">No source chunks were retrieved for this query.</div>`;
    return;
  }

  const validSet = new Set(validMarkers);
  panel.innerHTML = contexts
    .map((ctx, idx) => {
      const marker = idx + 1;
      const citedBadge = validSet.has(marker)
        ? `<span class="badge badge-ok">Cited</span>`
        : "";
      const pageLabel = ctx.page_number !== null && ctx.page_number !== undefined
        ? ` · p. ${ctx.page_number}`
        : "";
      const fusion = (ctx.metadata && ctx.metadata.fusion_sources) || null;
      let provHtml = `<span>id: <code>${escapeHtml(ctx.chunk_id)}</code></span><span>retriever: ${escapeHtml(ctx.retriever)}</span>`;
      if (fusion) {
        const parts = Object.entries(fusion).map(
          ([k, v]) => `${k} #${v.rank} (${Number(v.raw_score).toFixed(3)})`
        );
        provHtml += `<span>RRF: ${escapeHtml(parts.join(" + "))}</span>`;
      }
      if (ctx.metadata && ctx.metadata.prior_rank !== undefined) {
        provHtml += `<span>pre-rerank #${ctx.metadata.prior_rank}</span>`;
      }

      return `
        <article class="source-card ${highlightMarker === marker ? "highlighted" : ""}" id="source-card-${marker}">
          <div class="source-card-top">
            <div style="display:flex;align-items:center;gap:6px;min-width:0;">
              <span class="source-marker">[${marker}]</span>
              <span class="source-file">${escapeHtml(ctx.source_file)}${pageLabel}</span>
              ${citedBadge}
            </div>
            <span class="source-score">score ${Number(ctx.score).toFixed(4)}</span>
          </div>
          <div class="source-section">${escapeHtml(ctx.section_title)}</div>
          <div class="source-text">${escapeHtml(ctx.text)}</div>
          <div class="source-provenance">${provHtml}</div>
        </article>
      `;
    })
    .join("");

  if (highlightMarker !== null) {
    const target = document.getElementById(`source-card-${highlightMarker}`);
    if (target) {
      target.scrollIntoView({ behavior: "smooth", block: "nearest" });
    }
  }
}

function appendUserMessage(text) {
  document.getElementById("chat-empty-state")?.remove();
  const list = document.getElementById("chat-messages");
  const msg = document.createElement("div");
  msg.className = "msg user";
  msg.innerHTML = `<div class="msg-bubble">${escapeHtml(text)}</div>`;
  list.appendChild(msg);
  list.scrollTop = list.scrollHeight;
}

function appendAssistantMessage(payload) {
  const list = document.getElementById("chat-messages");
  const msg = document.createElement("div");
  msg.className = "msg assistant";

  const groundedBadge = payload.grounded
    ? `<span class="badge badge-ok">Grounded</span>`
    : `<span class="badge badge-err">Unverified Citation</span>`;
  const modeLabel = MODE_LABELS[payload.retrieval_mode] || payload.retrieval_mode;
  const answerHtml = formatAnswerWithCitations(
    payload.answer,
    payload.valid_citation_markers,
    payload.invalid_citation_markers
  );

  msg.innerHTML = `
    <div class="msg-bubble">${answerHtml}</div>
    <div class="msg-meta">
      ${groundedBadge}
      <span class="badge badge-blue">${escapeHtml(modeLabel)}</span>
      <span>retrieval ${payload.retrieval_latency_ms} ms</span>
      <span>total ${payload.total_latency_ms} ms</span>
      <span>llm: ${escapeHtml((payload.provider || "").toLowerCase())}</span>
      <button type="button" class="cite-chip" data-show-sources="1">Inspect ${payload.contexts.length} sources</button>
    </div>
  `;

  msg.querySelectorAll("[data-cite]").forEach((chip) => {
    chip.addEventListener("click", () => {
      renderSourcesPanel(payload.contexts, payload.valid_citation_markers, Number(chip.dataset.cite));
    });
  });
  msg.querySelector("[data-show-sources]")?.addEventListener("click", () => {
    renderSourcesPanel(payload.contexts, payload.valid_citation_markers, null);
  });

  list.appendChild(msg);
  list.scrollTop = list.scrollHeight;
  renderSourcesPanel(payload.contexts, payload.valid_citation_markers, null);
}

async function handleChatSubmit(question) {
  const trimmed = question.trim();
  if (!trimmed) return;
  const input = document.getElementById("chat-input");
  const sendBtn = document.getElementById("chat-send-btn");
  const topK = Number(document.getElementById("chat-topk").value);
  const sourceFile = document.getElementById("chat-source-filter").value || null;

  appendUserMessage(trimmed);
  input.value = "";
  sendBtn.disabled = true;
  sendBtn.textContent = "...";

  try {
    const payload = await apiFetch("/api/query", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        question: trimmed,
        mode: state.selectedMode,
        top_k: topK,
        source_file: sourceFile,
      }),
    });
    appendAssistantMessage(payload);
  } catch (err) {
    const list = document.getElementById("chat-messages");
    const errDiv = document.createElement("div");
    errDiv.className = "msg assistant";
    errDiv.innerHTML = `<div class="msg-bubble" style="border-color:#fca5a5;background:#fef2f2;color:#991b1b;">Error: ${escapeHtml(err.message)}</div>`;
    list.appendChild(errDiv);
    list.scrollTop = list.scrollHeight;
    showToast(`Query failed: ${err.message}`, "error");
  } finally {
    sendBtn.disabled = false;
    sendBtn.textContent = "Ask";
  }
}

/* ---------------- Compare Retrieval ---------------- */
async function handleCompareSubmit(e) {
  e.preventDefault();
  const question = document.getElementById("compare-input").value.trim();
  const topK = Number(document.getElementById("compare-topk").value);
  const btn = document.getElementById("btn-compare");
  const grid = document.getElementById("compare-grid");
  if (!question) return;

  btn.disabled = true;
  btn.textContent = "Comparing...";
  try {
    const data = await apiFetch("/api/compare", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ question, top_k: topK }),
    });

    const modes = ["dense", "bm25", "hybrid", "hybrid_rerank"];
    grid.innerHTML = modes
      .map((mode) => {
        const entry = data.modes[mode];
        const itemsHtml = entry.results.length
          ? entry.results
              .map((r) => {
                const page = r.page_number !== null ? ` (p. ${r.page_number})` : "";
                return `
                  <div class="compare-item">
                    <div class="compare-item-top">
                      <span>#${r.rank} · ${escapeHtml(r.source_file)}${page}</span>
                      <span>${Number(r.score).toFixed(4)}</span>
                    </div>
                    <div class="compare-item-sec">${escapeHtml(r.section_title)}</div>
                    <div class="compare-item-text">${escapeHtml(r.text)}</div>
                  </div>
                `;
              })
              .join("")
          : `<div class="sources-placeholder">No results matched.</div>`;

        return `
          <div class="card compare-col">
            <div class="compare-col-header" style="border-top: 3px solid ${MODE_COLORS[mode]};">
              <h3>${MODE_LABELS[mode]}</h3>
              <span class="meta-pill">${entry.latency_ms} ms</span>
            </div>
            <div class="compare-col-body">${itemsHtml}</div>
          </div>
        `;
      })
      .join("");
  } catch (err) {
    grid.innerHTML = `<div class="card compare-empty" style="color:#991b1b;">Error: ${escapeHtml(err.message)}</div>`;
    showToast(`Compare failed: ${err.message}`, "error");
  } finally {
    btn.disabled = false;
    btn.textContent = "Compare All 4 Modes";
  }
}

/* ---------------- Evaluation Dashboard ---------------- */
function renderEvaluationReport(report) {
  const k = report.top_k || 5;
  const summary = report.summary_by_mode || {};
  const b = report.backends || {};
  document.getElementById("eval-backend-note").textContent =
    `Backends: embed=${b.embedding || "-"} | store=${b.vector_store || "-"} | rerank=${b.reranker || "-"} | llm=${b.llm || "-"}`;
  document.getElementById("eval-timestamp").textContent = report.timestamp_utc
    ? `Updated ${new Date(report.timestamp_utc).toLocaleString()}`
    : "—";

  const focus = summary.hybrid_rerank || summary.hybrid || summary.dense || {};
  document.getElementById("kpi-hit").textContent = focus[`hit_at_${k}`] !== undefined ? focus[`hit_at_${k}`].toFixed(3) : "—";
  document.getElementById("kpi-recall").textContent = focus[`recall_at_${k}`] !== undefined ? focus[`recall_at_${k}`].toFixed(3) : "—";
  document.getElementById("kpi-mrr").textContent = focus.mrr !== undefined ? focus.mrr.toFixed(3) : "—";
  document.getElementById("kpi-ndcg").textContent = focus[`ndcg_at_${k}`] !== undefined ? focus[`ndcg_at_${k}`].toFixed(3) : "—";
  document.getElementById("kpi-grounded").textContent = focus.grounded_rate !== undefined ? `${(focus.grounded_rate * 100).toFixed(0)}%` : "—";
  document.getElementById("kpi-latency").textContent = focus.avg_retrieval_latency_ms !== undefined ? `${focus.avg_retrieval_latency_ms} ms` : "—";

  // Quality grouped bar chart
  const modes = ["dense", "bm25", "hybrid", "hybrid_rerank"].filter((m) => summary[m]);
  const metricDefs = [
    [`hit_at_${k}`, `Hit@${k}`],
    [`recall_at_${k}`, `Recall@${k}`],
    ["mrr", "MRR"],
    [`ndcg_at_${k}`, `NDCG@${k}`],
    [`context_keyword_recall_at_${k}`, `Context Keyword Recall@${k}`],
    ["answer_keyword_recall", "Answer Keyword Recall"],
  ];

  document.getElementById("eval-metrics-chart").innerHTML = metricDefs
    .map(([key, label]) => {
      const bars = modes
        .map((m) => {
          const val = Number(summary[m][key] ?? 0);
          return `
            <div class="bar-row">
              <span>${MODE_LABELS[m]}</span>
              <div class="bar-track">
                <div class="bar-fill" style="width:${Math.max(0, Math.min(100, val * 100))}%;background:${MODE_COLORS[m]};"></div>
              </div>
              <span class="bar-val">${val.toFixed(3)}</span>
            </div>
          `;
        })
        .join("");
      return `<div class="metric-group"><div class="metric-group-label">${label}</div><div class="metric-bars">${bars}</div></div>`;
    })
    .join("");

  // Latency bar chart
  const maxLat = Math.max(...modes.map((m) => Number(summary[m].avg_retrieval_latency_ms || 0)), 1);
  document.getElementById("eval-latency-chart").innerHTML = modes
    .map((m) => {
      const val = Number(summary[m].avg_retrieval_latency_ms || 0);
      return `
        <div class="bar-row">
          <span>${MODE_LABELS[m]}</span>
          <div class="bar-track">
            <div class="bar-fill" style="width:${Math.min(100, (val / maxLat) * 100)}%;background:${MODE_COLORS[m]};"></div>
          </div>
          <span class="bar-val">${val.toFixed(2)} ms</span>
        </div>
      `;
    })
    .join("");

  // Ragas status box
  const ragas = report.ragas || {};
  const ragasText = document.getElementById("ragas-status-text");
  if (ragas.status === "completed") {
    ragasText.innerHTML = `<strong>Completed</strong> (judge: ${escapeHtml(ragas.judge || "-")}) — ` +
      escapeHtml(JSON.stringify(ragas.scores_by_mode));
  } else {
    ragasText.innerHTML = `<strong>Skipped:</strong> ${escapeHtml(ragas.reason || "Not run.")}`;
  }

  // Summary table
  document.getElementById("eval-summary-tbody").innerHTML = modes
    .map((m) => {
      const s = summary[m];
      return `
        <tr>
          <td><strong>${MODE_LABELS[m]}</strong></td>
          <td>${Number(s[`hit_at_${k}`]).toFixed(4)}</td>
          <td>${Number(s[`recall_at_${k}`]).toFixed(4)}</td>
          <td>${Number(s.mrr).toFixed(4)}</td>
          <td>${Number(s[`ndcg_at_${k}`]).toFixed(4)}</td>
          <td>${Number(s[`context_keyword_recall_at_${k}`]).toFixed(4)}</td>
          <td>${s.answer_keyword_recall !== null ? Number(s.answer_keyword_recall).toFixed(4) : "—"}</td>
          <td>${(Number(s.grounded_rate) * 100).toFixed(0)}%</td>
          <td>${s.invalid_citation_cases}</td>
          <td>${Number(s.avg_retrieval_latency_ms).toFixed(2)}</td>
        </tr>
      `;
    })
    .join("");

  // Per-case inspection (hybrid_rerank)
  const cases = (report.details_by_mode && report.details_by_mode.hybrid_rerank) || [];
  document.getElementById("eval-cases-count").textContent = `${cases.length} cases`;
  document.getElementById("eval-cases-tbody").innerHTML = cases
    .map((c) => {
      const hit = c.unanswerable
        ? `<span class="badge badge-blue">Refusal Test</span>`
        : c.metrics.hit_at_k >= 1
          ? `<span class="badge badge-ok">Yes</span>`
          : `<span class="badge badge-err">No</span>`;
      const grounded = c.grounded
        ? `<span class="badge badge-ok">Yes</span>`
        : `<span class="badge badge-err">No</span>`;
      return `
        <tr>
          <td><code>${escapeHtml(c.id)}</code></td>
          <td>${escapeHtml(c.category)}</td>
          <td>${escapeHtml(c.question)}</td>
          <td>${escapeHtml((c.expected_sources || []).join(", ") || "Refuse")}</td>
          <td>${escapeHtml((c.retrieved_sources || []).slice(0, 2).join(", "))}</td>
          <td>${hit}</td>
          <td>${c.unanswerable ? "—" : Number(c.metrics.mrr).toFixed(2)}</td>
          <td>${grounded}</td>
        </tr>
      `;
    })
    .join("");
}

async function loadLatestEvaluation() {
  try {
    const res = await apiFetch("/api/eval/latest");
    if (res.status === "ok" && res.report) {
      renderEvaluationReport(res.report);
    } else {
      document.getElementById("eval-backend-note").textContent =
        "No saved evaluation report yet. Click Run Evaluation to benchmark all 4 retrieval modes.";
    }
  } catch (err) {
    showToast(`Failed to load evaluation report: ${err.message}`, "error");
  }
}

async function runEvaluation() {
  const btn = document.getElementById("btn-run-eval");
  const topK = Number(document.getElementById("eval-topk").value);
  const runRagas = document.getElementById("eval-run-ragas").checked;

  btn.disabled = true;
  btn.textContent = "Running...";
  try {
    const res = await apiFetch("/api/eval/run", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ top_k: topK, run_ragas: runRagas }),
    });
    renderEvaluationReport(res.report);
    showToast("Evaluation complete!", "success");
  } catch (err) {
    showToast(`Evaluation failed: ${err.message}`, "error");
  } finally {
    btn.disabled = false;
    btn.textContent = "Run Evaluation";
  }
}

/* ---------------- Wire Event Listeners ---------------- */
document.addEventListener("DOMContentLoaded", () => {
  // Navigation
  document.querySelectorAll(".nav-btn").forEach((btn) => {
    btn.addEventListener("click", () => switchTab(btn.dataset.tab));
  });

  // Retrieval mode selector
  document.querySelectorAll(".mode-pill").forEach((pill) => {
    pill.addEventListener("click", () => {
      state.selectedMode = pill.dataset.mode;
      document.querySelectorAll(".mode-pill").forEach((p) => p.classList.remove("active"));
      pill.classList.add("active");
    });
  });

  // Chat form & starter prompts
  document.getElementById("chat-form").addEventListener("submit", (e) => {
    e.preventDefault();
    handleChatSubmit(document.getElementById("chat-input").value);
  });
  document.querySelectorAll(".starter-btn").forEach((btn) => {
    btn.addEventListener("click", () => handleChatSubmit(btn.dataset.q));
  });

  // Upload dropzone
  const dropzone = document.getElementById("upload-dropzone");
  const fileInput = document.getElementById("file-input");
  document.getElementById("btn-browse").addEventListener("click", () => fileInput.click());
  fileInput.addEventListener("change", (e) => {
    uploadFiles(e.target.files);
    e.target.value = "";
  });
  dropzone.addEventListener("dragover", (e) => {
    e.preventDefault();
    dropzone.classList.add("dragover");
  });
  dropzone.addEventListener("dragleave", () => dropzone.classList.remove("dragover"));
  dropzone.addEventListener("drop", (e) => {
    e.preventDefault();
    dropzone.classList.remove("dragover");
    uploadFiles(e.dataTransfer.files);
  });

  // Actions
  document.getElementById("btn-ingest").addEventListener("click", runIngest);
  document.getElementById("btn-index").addEventListener("click", runIndex);
  document.getElementById("compare-form").addEventListener("submit", handleCompareSubmit);
  document.getElementById("btn-run-eval").addEventListener("click", runEvaluation);

  // Initial load
  refreshStatus();
});
