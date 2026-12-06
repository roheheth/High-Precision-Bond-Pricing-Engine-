/* BondEngine Vanilla JS UI — zero runtime network calls outside same-origin API */
(() => {
  "use strict";

  const state = {
    lastResult: null,
    lastRisk: null,
    lastCurve: null,
    batchResults: [],
    batchPage: 0,
    batchPageSize: 50,
    presets: [],
    charts: {},
  };

  const $ = (id) => document.getElementById(id);

  function fmtNum(val, decimals = 4) {
    if (val === null || val === undefined || Number.isNaN(Number(val))) return "—";
    return Number(val).toFixed(decimals);
  }

  function escapeHtml(value) {
    return String(value ?? "")
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;")
      .replace(/'/g, "&#39;");
  }

  function showError(errObj) {
    const banner = $("global-error");
    const code = errObj?.code || "ERROR";
    const msg = errObj?.message || "Unexpected request error";
    const hint = errObj?.fix_hint || "";
    $("global-error-code").textContent = code;
    $("global-error-msg").textContent = " — " + msg;
    $("global-error-hint").textContent = hint ? "Fix hint: " + hint : "";
    banner.classList.remove("hidden");
  }

  function clearError() {
    $("global-error").classList.add("hidden");
  }

  async function apiFetch(url, options = {}) {
    clearError();
    const resp = await fetch(url, options);
    const data = await resp.json();
    if (!resp.ok) {
      throw data.error || { code: "HTTP_" + resp.status, message: resp.statusText, fix_hint: "" };
    }
    return data;
  }

  // Theme toggle
  function initTheme() {
    const btn = $("theme-toggle");
    btn.addEventListener("click", () => {
      const root = document.documentElement;
      const isDark = root.getAttribute("data-theme") !== "light";
      root.setAttribute("data-theme", isDark ? "light" : "dark");
      $("theme-icon").textContent = isDark ? "☾" : "☀";
      $("theme-label").textContent = isDark ? "Dark Mode" : "Light Mode";
      redrawChartsOnTheme();
    });
  }

  function chartColors() {
    const style = getComputedStyle(document.documentElement);
    return {
      text: style.getPropertyValue("--text").trim(),
      muted: style.getPropertyValue("--text-muted").trim(),
      border: style.getPropertyValue("--border").trim(),
      primary: style.getPropertyValue("--primary").trim(),
      pos: style.getPropertyValue("--positive").trim(),
      neg: style.getPropertyValue("--negative").trim(),
      warn: style.getPropertyValue("--warning").trim(),
    };
  }

  function destroyChart(key) {
    if (state.charts[key]) {
      state.charts[key].destroy();
      delete state.charts[key];
    }
  }

  function redrawChartsOnTheme() {
    if (state.lastResult?.price_yield_curve) renderPricerChart(state.lastResult.price_yield_curve);
    if (state.lastRisk?.shock_curve) renderRiskChart(state.lastRisk.shock_curve);
    if (state.lastCurve) renderCurveChart(state.lastCurve);
  }

  // Navigation across 7 screens
  function switchScreen(name) {
    document.querySelectorAll(".nav-item").forEach((btn) => {
      const active = btn.dataset.screen === name;
      btn.classList.toggle("active", active);
      btn.setAttribute("aria-current", active ? "page" : "false");
    });
    document.querySelectorAll(".screen").forEach((sec) => {
      sec.classList.toggle("active", sec.id === "screen-" + name);
    });
  }

  function initNav() {
    document.querySelectorAll(".nav-item").forEach((btn) => {
      btn.addEventListener("click", () => switchScreen(btn.dataset.screen));
    });
    $("jump-cashflows").addEventListener("click", () => switchScreen("cashflows"));
    $("jump-risk").addEventListener("click", () => {
      switchScreen("risk");
      loadRiskScreen();
    });
    $("global-error-dismiss").addEventListener("click", clearError);
  }

  // Read Term Sheet Form + inline validation
  function readFormTermSheet() {
    const fields = [
      ["ts-id", "err-ts-id", (v) => v.trim().length > 0, "Identifier required"],
      ["ts-currency", "err-ts-currency", (v) => /^[A-Za-z]{3}$/.test(v.trim()), "3-letter currency code required"],
      ["ts-face", "err-ts-face", (v) => Number(v) > 0, "Face value must be > 0"],
      ["ts-coupon", "err-ts-coupon", (v) => v !== "" && Number(v) >= 0, "Coupon % must be >= 0"],
      ["ts-issue", "err-ts-issue", (v) => Boolean(v), "Issue date required"],
      ["ts-maturity", "err-ts-maturity", (v) => Boolean(v) && v > $("ts-issue").value, "Maturity must be after issue"],
      ["ts-settlement", "err-ts-settlement", (v) => Boolean(v), "Settlement date required"],
    ];

    let ok = true;
    for (const [inputId, errId, checkFn, msg] of fields) {
      const el = $(inputId);
      const errEl = $(errId);
      const valid = checkFn(el.value);
      el.classList.toggle("invalid", !valid);
      errEl.textContent = valid ? "" : msg;
      if (!valid) ok = false;
    }
    if (!ok) return null;

    const ts = {
      identifier: $("ts-id").value.trim(),
      currency: $("ts-currency").value.trim().toUpperCase(),
      face_value: Number($("ts-face").value),
      coupon_rate: Number($("ts-coupon").value) / 100.0,
      frequency: Number($("ts-freq").value),
      day_count: $("ts-daycount").value,
      issue_date: $("ts-issue").value,
      maturity_date: $("ts-maturity").value,
      first_coupon_date: $("ts-first-cpn").value || null,
      last_regular_date: $("ts-last-reg").value || null,
      business_day_convention: $("ts-bdc").value,
      end_of_month: $("ts-eom").checked,
      redemption_percent: 100.0,
    };
    return ts;
  }

  function initSolveToggle() {
    document.querySelectorAll('input[name="solve-for"]').forEach((radio) => {
      radio.addEventListener("change", () => {
        const solveYield = radio.value === "yield" && radio.checked;
        $("wrap-yield-input").classList.toggle("hidden", solveYield);
        $("wrap-price-input").classList.toggle("hidden", !solveYield);
      });
    });
  }

  async function calculatePricer() {
    const ts = readFormTermSheet();
    if (!ts) return;

    const settle = $("ts-settlement").value;
    const comp = $("ts-compounding").value;
    const solveMode = document.querySelector('input[name="solve-for"]:checked').value;

    $("pricer-loading").classList.remove("hidden");
    $("pricer-status").textContent = "Calculating...";

    try {
      let data;
      if (solveMode === "price") {
        const yPct = Number($("ts-yield").value);
        data = await apiFetch("/price", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({
            term_sheet: ts,
            settlement_date: settle,
            yield_value: yPct / 100.0,
            compounding: comp,
            include_risk: true,
          }),
        });
      } else {
        const targetP = Number($("ts-target-price").value);
        data = await apiFetch("/yield", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({
            term_sheet: ts,
            settlement_date: settle,
            price: targetP,
            is_clean: true,
            compounding: comp,
          }),
        });
        $("ts-yield").value = (data.yield_value * 100.0).toFixed(6);
      }

      state.lastResult = data;
      $("topbar-asof").textContent = settle;
      renderPricerResults(data);
      renderCashFlowTable(data.audit_trail || []);
      await loadRiskScreen();
      await loadPriceYieldElasticity();
      $("pricer-status").textContent = "Updated";
    } catch (err) {
      showError(err);
      $("pricer-status").textContent = "Error";
    } finally {
      $("pricer-loading").classList.add("hidden");
    }
  }

  function renderPricerResults(data) {
    $("pricer-empty").classList.add("hidden");
    $("res-clean").textContent = fmtNum(data.clean_price_rounded ?? data.clean_price, 4);
    $("res-accrued").textContent = fmtNum(data.accrued_interest_rounded ?? data.accrued_interest, 4);
    $("res-dirty").textContent = fmtNum(data.dirty_price_rounded ?? data.dirty_price, 4);
    $("res-ytm").textContent = data.yield_value !== undefined ? fmtNum(data.yield_value * 100.0, 4) + "%" : "—";
    const risk = data.risk;
    $("res-moddur").textContent = risk ? fmtNum(risk.modified_duration, 4) : "—";
    $("res-cvx").textContent = risk ? fmtNum(risk.convexity, 4) : "—";
    $("res-dv01").textContent = risk ? fmtNum(risk.dv01_per_100_face, 4) : "—";
    $("res-meta").textContent = data.method
      ? `${data.method} (${data.iterations} it)`
      : data.compounding;
    if (data.price_yield_curve) renderPricerChart(data.price_yield_curve);
  }

  function renderPricerChart(points) {
    if (typeof Chart === "undefined" || !points.length) return;
    destroyChart("pricer");
    const c = chartColors();
    const ctx = $("chart-pricer-py").getContext("2d");
    state.charts.pricer = new Chart(ctx, {
      type: "line",
      data: {
        labels: points.map((p) => (p.yield_value * 100).toFixed(2) + "%"),
        datasets: [
          {
            label: "Clean Price",
            data: points.map((p) => p.clean_price),
            borderColor: c.primary,
            backgroundColor: "rgba(79, 107, 237, 0.12)",
            tension: 0.25,
            fill: true,
          },
        ],
      },
      options: {
        responsive: true,
        plugins: { legend: { labels: { color: c.text } } },
        scales: {
          x: { ticks: { color: c.muted }, grid: { color: c.border } },
          y: { ticks: { color: c.muted }, grid: { color: c.border } },
        },
      },
    });
  }

  // Screen 2: Cash flows
  function renderCashFlowTable(rows) {
    const tbody = $("cf-tbody");
    const tfoot = $("cf-tfoot");
    tbody.innerHTML = "";
    tfoot.innerHTML = "";
    $("cf-empty").classList.toggle("hidden", rows.length > 0);
    if (!rows.length) return;

    let sumCpn = 0;
    let sumPrin = 0;
    let sumPv = 0;

    rows.forEach((r) => {
      sumCpn += r.coupon_amount;
      sumPrin += r.principal_amount;
      sumPv += r.present_value;
      const tr = document.createElement("tr");
      if (r.is_stub) tr.classList.add("stub-row");
      tr.innerHTML = `
        <td class="mono">${escapeHtml(r.period_index + 1)}</td>
        <td class="mono">${escapeHtml(r.accrual_start)}</td>
        <td class="mono">${escapeHtml(r.accrual_end)}</td>
        <td class="mono">${escapeHtml(r.payment_date)}</td>
        <td>${r.is_stub ? '<span class="badge badge-warn">STUB</span>' : "Regular"}</td>
        <td class="num">${escapeHtml(fmtNum(r.day_count_fraction, 6))}</td>
        <td class="num">${escapeHtml(fmtNum(r.coupon_amount, 4))}</td>
        <td class="num">${escapeHtml(fmtNum(r.principal_amount, 4))}</td>
        <td class="num">${escapeHtml(fmtNum(r.discount_factor, 6))}</td>
        <td class="num">${escapeHtml(fmtNum(r.present_value, 4))}</td>
      `;
      tbody.appendChild(tr);
    });

    tfoot.innerHTML = `
      <tr>
        <td colspan="6">TOTALS (${escapeHtml(rows.length)} periods)</td>
        <td class="num">${escapeHtml(fmtNum(sumCpn, 4))}</td>
        <td class="num">${escapeHtml(fmtNum(sumPrin, 4))}</td>
        <td class="num">—</td>
        <td class="num">${escapeHtml(fmtNum(sumPv, 4))}</td>
      </tr>
    `;
  }

  function exportCashFlowsCsv() {
    const rows = state.lastResult?.audit_trail || [];
    if (!rows.length) return;
    const headers = [
      "period_index", "accrual_start", "accrual_end", "payment_date",
      "is_stub", "day_count_fraction", "coupon_amount", "principal_amount",
      "discount_factor", "present_value",
    ];
    const lines = [headers.join(",")];
    rows.forEach((r) => lines.push(headers.map((h) => r[h]).join(",")));
    const blob = new Blob([lines.join("\n")], { type: "text/csv;charset=utf-8" });
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    a.href = url;
    a.download = `${state.lastResult.term_sheet_id}_cashflows.csv`;
    a.click();
    URL.revokeObjectURL(url);
  }

  // Screen 3: Risk & Sensitivity
  async function loadRiskScreen() {
    const ts = readFormTermSheet();
    if (!ts) return;
    const settle = $("ts-settlement").value;
    const yVal = Number($("ts-yield").value) / 100.0;
    const shockBp = Number($("risk-shock-slider").value);

    try {
      const data = await apiFetch("/risk", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          term_sheet: ts,
          settlement_date: settle,
          yield_value: yVal,
          compounding: $("ts-compounding").value,
          bump_bp: 1.0,
          shock_bp: shockBp,
        }),
      });
      state.lastRisk = data;
      renderRiskScreen(data);
    } catch (err) {
      showError(err);
    }
  }

  function renderRiskScreen(data) {
    const s = data.shock_estimate;
    $("risk-exact-dp").textContent = fmtNum(s.exact_change, 4);
    $("risk-dur-dp").textContent = fmtNum(s.duration_only_change, 4);
    $("risk-durcvx-dp").textContent = fmtNum(s.duration_convexity_change, 4);

    const b = data.bump;
    const a = data.analytic;
    $("risk-badge-bar").innerHTML = b.passed
      ? '<span class="badge badge-pass">✓ PASS — Analytic matches Bump-and-Reprice</span>'
      : '<span class="badge badge-fail">✕ FAIL — Tolerance exceeded</span>';

    const rows = [
      ["Modified Duration", a.modified_duration, b.modified_duration, b.mod_dur_abs_diff, b.mod_dur_abs_diff <= 1e-4],
      ["Convexity", a.convexity, b.convexity, b.convexity_abs_diff, b.convexity_abs_diff <= 1e-2],
      ["DV01 (/100 face)", a.dv01_per_100_face, b.dv01_per_100_face, b.dv01_abs_diff, b.dv01_abs_diff <= 1e-6],
    ];
    $("risk-compare-tbody").innerHTML = rows
      .map(
        ([name, av, bv, diff, ok]) => `
        <tr>
          <td>${escapeHtml(name)}</td>
          <td class="num">${escapeHtml(fmtNum(av, 6))}</td>
          <td class="num">${escapeHtml(fmtNum(bv, 6))}</td>
          <td class="num">${escapeHtml(Number(diff).toExponential(2))}</td>
          <td>${ok ? '<span class="badge badge-pass">✓ PASS</span>' : '<span class="badge badge-fail">✕ FAIL</span>'}</td>
        </tr>
      `
      )
      .join("");

    renderRiskChart(data.shock_curve || []);
  }

  function renderRiskChart(points) {
    if (typeof Chart === "undefined" || !points.length) return;
    destroyChart("risk");
    const c = chartColors();
    const ctx = $("chart-risk-curve").getContext("2d");
    state.charts.risk = new Chart(ctx, {
      type: "line",
      data: {
        labels: points.map((p) => p.shock_bp + " bp"),
        datasets: [
          { label: "Exact Reprice ΔP", data: points.map((p) => p.exact_change), borderColor: c.primary, tension: 0.2 },
          { label: "Duration-Only ΔP", data: points.map((p) => p.duration_only_change), borderColor: c.neg, borderDash: [5, 5], tension: 0 },
          { label: "Duration + Convexity ΔP", data: points.map((p) => p.duration_convexity_change), borderColor: c.pos, tension: 0.2 },
        ],
      },
      options: {
        responsive: true,
        plugins: { legend: { labels: { color: c.text } } },
        scales: {
          x: { ticks: { color: c.muted }, grid: { color: c.border } },
          y: { ticks: { color: c.muted }, grid: { color: c.border } },
        },
      },
    });
  }

  // Screen 4: Batch
  function initBatch() {
    const drop = $("batch-dropzone");
    const fileInput = $("batch-file-input");

    drop.addEventListener("click", () => fileInput.click());
    drop.addEventListener("keydown", (e) => {
      if (e.key === "Enter" || e.key === " ") {
        e.preventDefault();
        fileInput.click();
      }
    });
    drop.addEventListener("dragover", (e) => {
      e.preventDefault();
      drop.classList.add("drag-over");
    });
    drop.addEventListener("dragleave", () => drop.classList.remove("drag-over"));
    drop.addEventListener("drop", (e) => {
      e.preventDefault();
      drop.classList.remove("drag-over");
      if (e.dataTransfer.files.length) uploadBatchFile(e.dataTransfer.files[0]);
    });
    fileInput.addEventListener("change", () => {
      if (fileInput.files.length) uploadBatchFile(fileInput.files[0]);
    });

    $("btn-batch-sample").addEventListener("click", runSampleBatch);
    $("batch-prev-page").addEventListener("click", () => {
      if (state.batchPage > 0) {
        state.batchPage--;
        renderBatchPage();
      }
    });
    $("batch-next-page").addEventListener("click", () => {
      const maxPage = Math.max(0, Math.ceil(state.batchResults.length / state.batchPageSize) - 1);
      if (state.batchPage < maxPage) {
        state.batchPage++;
        renderBatchPage();
      }
    });
    $("btn-batch-dl-csv").addEventListener("click", () => downloadBatch("csv"));
    $("btn-batch-dl-ndjson").addEventListener("click", () => downloadBatch("ndjson"));
  }

  async function uploadBatchFile(file) {
    const form = new FormData();
    form.append("file", file);
    await executeBatchRequest("/batch", { method: "POST", body: form });
  }

  async function runSampleBatch() {
    try {
      const samp = await apiFetch("/samples/bonds?limit=100");
      const items = samp.sample_rows.map((r) => ({
        term_sheet: r.term_sheet,
        settlement_date: r.settlement_date,
        yield_value: r.yield_value,
      }));
      await executeBatchRequest("/batch", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ items }),
      });
    } catch (err) {
      showError(err);
    }
  }

  async function executeBatchRequest(url, options) {
    const progWrap = $("batch-progress-wrap");
    const progBar = $("batch-progress-bar");
    progWrap.classList.remove("hidden");
    progBar.style.width = "40%";

    try {
      const data = await apiFetch(url, options);
      progBar.style.width = "100%";
      state.batchResults = data.results || [];
      state.batchPage = 0;

      $("b-sum-total").textContent = data.total_rows;
      $("b-sum-ok").textContent = data.succeeded;
      $("b-sum-err").textContent = data.failed;
      $("b-sum-bps").textContent = Math.round(data.bonds_per_second).toLocaleString() + " /s";
      $("b-sum-elapsed").textContent = fmtNum(data.elapsed_seconds * 1000, 1) + " ms";
      $("b-sum-hash").textContent = "#" + (data.output_hash || "").slice(0, 10);

      $("btn-batch-dl-csv").disabled = state.batchResults.length === 0;
      $("btn-batch-dl-ndjson").disabled = state.batchResults.length === 0;
      renderBatchPage();
    } catch (err) {
      showError(err);
    } finally {
      setTimeout(() => {
        progWrap.classList.add("hidden");
        progBar.style.width = "0%";
      }, 400);
    }
  }

  function renderBatchPage() {
    const rows = state.batchResults;
    $("batch-empty").classList.toggle("hidden", rows.length > 0);
    const start = state.batchPage * state.batchPageSize;
    const end = Math.min(rows.length, start + state.batchPageSize);
    const slice = rows.slice(start, end);
    $("batch-page-info").textContent = rows.length ? `${start + 1}–${end} of ${rows.length}` : "0–0 of 0";
    $("batch-prev-page").disabled = state.batchPage === 0;
    $("batch-next-page").disabled = end >= rows.length;

    $("batch-tbody").innerHTML = slice
      .map((r) => {
        const isOk = r.status === "ok";
        const badge = isOk
          ? '<span class="badge badge-pass">✓ OK</span>'
          : '<span class="badge badge-fail">✕ ERR</span>';
        const errText = r.error ? `${r.error.code}: ${r.error.message}` : "—";
        return `
          <tr>
            <td class="num">${escapeHtml(r.row_index)}</td>
            <td class="mono">${escapeHtml(r.identifier)}</td>
            <td>${badge}</td>
            <td class="num">${escapeHtml(fmtNum(r.clean_price, 4))}</td>
            <td class="num">${escapeHtml(fmtNum(r.accrued_interest, 4))}</td>
            <td class="num">${escapeHtml(fmtNum(r.dirty_price, 4))}</td>
            <td class="num">${r.yield_value !== null ? escapeHtml(fmtNum(r.yield_value * 100, 4) + "%") : "—"}</td>
            <td class="num">${escapeHtml(fmtNum(r.modified_duration, 4))}</td>
            <td class="num">${escapeHtml(fmtNum(r.dv01_per_100_face, 4))}</td>
            <td>${escapeHtml(errText)}</td>
          </tr>
        `;
      })
      .join("");
  }

  function downloadBatch(fmt) {
    if (!state.batchResults.length) return;
    let text, mime, ext;
    if (fmt === "ndjson") {
      text = state.batchResults.map((r) => JSON.stringify(r)).join("\n");
      mime = "application/x-ndjson";
      ext = "ndjson";
    } else {
      const cols = ["row_index", "identifier", "status", "clean_price", "accrued_interest", "dirty_price", "yield_value", "modified_duration", "dv01_per_100_face"];
      const lines = [cols.join(",")];
      state.batchResults.forEach((r) => lines.push(cols.map((c) => r[c] ?? "").join(",")));
      text = lines.join("\n");
      mime = "text/csv";
      ext = "csv";
    }
    const blob = new Blob([text], { type: mime });
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    a.href = url;
    a.download = `bondengine_batch.${ext}`;
    a.click();
    URL.revokeObjectURL(url);
  }

  // Screen 5: Elasticity
  function initElasticity() {
    document.querySelectorAll("[data-elast-tab]").forEach((btn) => {
      btn.addEventListener("click", () => {
        const tab = btn.dataset.elastTab;
        document.querySelectorAll("[data-elast-tab]").forEach((b) => {
          const active = b.dataset.elastTab === tab;
          b.classList.toggle("active", active);
          b.setAttribute("aria-selected", active ? "true" : "false");
        });
        $("elast-tab-py").classList.toggle("hidden", tab !== "py");
        $("elast-tab-demand").classList.toggle("hidden", tab !== "demand");
      });
    });
    $("btn-load-demand").addEventListener("click", loadDemandElasticity);
  }

  async function loadPriceYieldElasticity() {
    const ts = readFormTermSheet();
    if (!ts) return;
    try {
      const data = await apiFetch("/elasticity/price-yield", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          term_sheet: ts,
          settlement_date: $("ts-settlement").value,
          yield_value: Number($("ts-yield").value) / 100.0,
          compounding: $("ts-compounding").value,
        }),
      });
      $("el-py-eps").textContent = fmtNum(data.elasticity, 6);
      $("el-py-dur").textContent = fmtNum(data.modified_duration, 4);
      $("el-py-cvx").textContent = fmtNum(data.convexity, 4);
      $("el-py-tbody").innerHTML = (data.shock_curve || [])
        .map(
          (p) => `
          <tr>
            <td class="num">${escapeHtml(p.shock_bp)}</td>
            <td class="num">${escapeHtml(fmtNum(p.shocked_yield * 100, 2))}%</td>
            <td class="num">${escapeHtml(fmtNum(p.exact_dirty_price, 4))}</td>
            <td class="num">${escapeHtml(fmtNum(p.exact_change, 4))}</td>
            <td class="num">${escapeHtml(fmtNum(p.duration_only_error, 6))}</td>
            <td class="num">${escapeHtml(fmtNum(p.duration_convexity_error, 6))}</td>
          </tr>
        `
        )
        .join("");
    } catch (err) {
      showError(err);
    }
  }

  async function loadDemandElasticity() {
    try {
      const data = await apiFetch("/samples/demand");
      $("el-dem-eps").textContent = fmtNum(data.epsilon, 4);
      $("el-dem-ci").textContent = `[${fmtNum(data.ci_low, 3)}, ${fmtNum(data.ci_high, 3)}]`;
      $("el-dem-r2").textContent = fmtNum(data.r_squared, 4);
      $("el-dem-band").textContent = `[${fmtNum(data.suggested_price_band[0], 2)}, ${fmtNum(data.suggested_price_band[1], 2)}]`;
      const srcTag = data.is_synthetic ? `[SYNTHETIC SAMPLE: ${data.dataset_label || "n=" + data.n_observations}] ` : "";
      $("el-dem-rationale").textContent = `${srcTag}${data.regime.toUpperCase()} (${data.estimator || "log_log_ols"}): ${data.recommendation_rationale}`;
      const notes = [...(data.assumptions || []), ...(data.limitations || []), ...(data.warnings || [])];
      $("el-dem-assumptions").innerHTML = notes.map((a) => `<li>${escapeHtml(a)}</li>`).join("");

      if (typeof Chart !== "undefined" && data.points?.length) {
        destroyChart("demand");
        const c = chartColors();
        const scatter = data.points.map((pt) => ({ x: Math.log(pt.price), y: Math.log(pt.quantity) }));
        const xs = scatter.map((p) => p.x);
        const minX = Math.min(...xs);
        const maxX = Math.max(...xs);
        const linePts = [
          { x: minX, y: data.intercept_a + data.epsilon * minX },
          { x: maxX, y: data.intercept_a + data.epsilon * maxX },
        ];
        state.charts.demand = new Chart($("chart-demand-fit").getContext("2d"), {
          type: "scatter",
          data: {
            datasets: [
              { label: "log(Q) vs log(P)", data: scatter, backgroundColor: c.primary },
              { label: "OLS Fit", data: linePts, type: "line", borderColor: c.pos, pointRadius: 0 },
            ],
          },
          options: {
            responsive: true,
            plugins: { legend: { labels: { color: c.text } } },
            scales: {
              x: { title: { display: true, text: "log(Price)", color: c.muted }, ticks: { color: c.muted }, grid: { color: c.border } },
              y: { title: { display: true, text: "log(Quantity)", color: c.muted }, ticks: { color: c.muted }, grid: { color: c.border } },
            },
          },
        });
      }
    } catch (err) {
      showError(err);
    }
  }

  // Screen 6: Curve
  async function loadSampleCurve() {
    const interp = $("curve-interp-select").value;
    try {
      const data = await apiFetch(`/samples/curve?interpolation=${encodeURIComponent(interp)}`);
      state.lastCurve = data;
      $("topbar-curve-chip").innerHTML = `Curve: <strong class="mono">${escapeHtml(data.name)} #${escapeHtml(data.short_hash)}</strong>`;
      $("cur-hash").textContent = "#" + data.short_hash;
      renderCurveChart(data);
    } catch (err) {
      showError(err);
    }
  }

  function renderCurveChart(data) {
    if (typeof Chart === "undefined" || !data?.evaluated_grid?.length) return;
    destroyChart("curve");
    const c = chartColors();
    const grid = data.evaluated_grid;
    state.charts.curve = new Chart($("chart-curve").getContext("2d"), {
      type: "line",
      data: {
        labels: grid.map((g) => g.tenor + "Y"),
        datasets: [
          { label: "Zero Rate (%)", data: grid.map((g) => g.rate * 100.0), borderColor: c.primary, yAxisID: "y", tension: 0.2 },
          { label: "Discount Factor", data: grid.map((g) => g.discount_factor), borderColor: c.pos, yAxisID: "y1", tension: 0.2 },
        ],
      },
      options: {
        responsive: true,
        plugins: { legend: { labels: { color: c.text } } },
        scales: {
          x: { ticks: { color: c.muted }, grid: { color: c.border } },
          y: { type: "linear", position: "left", ticks: { color: c.muted }, grid: { color: c.border } },
          y1: { type: "linear", position: "right", ticks: { color: c.muted }, grid: { drawOnChartArea: false } },
        },
      },
    });
  }

  async function priceOnCurve() {
    const ts = readFormTermSheet();
    if (!ts || !state.lastCurve) return;
    try {
      const curvePayload = {
        name: state.lastCurve.name,
        as_of_date: state.lastCurve.as_of_date,
        interpolation: $("curve-interp-select").value,
        points: state.lastCurve.points.map((p) => ({ tenor: p.tenor, rate: p.rate })),
      };
      const data = await apiFetch("/price", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          term_sheet: ts,
          settlement_date: $("ts-settlement").value,
          curve: curvePayload,
        }),
      });
      $("cur-clean").textContent = fmtNum(data.clean_price_rounded, 4);
      $("cur-dirty").textContent = fmtNum(data.dirty_price_rounded, 4);
      $("cur-hash").textContent = "#" + (data.curve_hash || "").slice(0, 8);
    } catch (err) {
      showError(err);
    }
  }

  async function solveZSpread() {
    const ts = readFormTermSheet();
    if (!ts || !state.lastCurve) return;
    try {
      const curvePayload = {
        name: state.lastCurve.name,
        as_of_date: state.lastCurve.as_of_date,
        interpolation: $("curve-interp-select").value,
        points: state.lastCurve.points.map((p) => ({ tenor: p.tenor, rate: p.rate })),
      };
      const data = await apiFetch("/zspread", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          term_sheet: ts,
          settlement_date: $("ts-settlement").value,
          price: Number($("zspread-price").value),
          is_clean: true,
          curve: curvePayload,
        }),
      });
      $("cur-zspread").textContent = fmtNum(data.z_spread_bps, 2) + " bp";
    } catch (err) {
      showError(err);
    }
  }

  // Screen 7: Verification Dashboard
  async function runVerification() {
    $("v-overall").textContent = "Running...";
    try {
      const data = await apiFetch("/verify");
      $("verify-empty").classList.add("hidden");
      $("v-overall").innerHTML = data.overall_passed
        ? '<span class="badge badge-pass">✓ ALL PASS</span>'
        : '<span class="badge badge-fail">✕ FAILED</span>';
      $("v-passed").textContent = `${data.passed_count} / ${data.total_invariants}`;
      $("v-cases").textContent = String(data.total_cases_tested);
      $("v-runtime").textContent = `${fmtNum(data.total_runtime_ms, 1)} ms`;

      $("verify-tbody").innerHTML = data.invariants
        .map(
          (inv) => `
          <tr>
            <td class="num">${escapeHtml(inv.id)}</td>
            <td>${escapeHtml(inv.name)}</td>
            <td>${inv.passed ? '<span class="badge badge-pass">✓ PASS</span>' : '<span class="badge badge-fail">✕ FAIL</span>'}</td>
            <td class="num">${escapeHtml(inv.cases_tested)}</td>
            <td class="num">${escapeHtml(fmtNum(inv.runtime_ms, 2))}</td>
            <td class="mono">${escapeHtml(inv.details)}</td>
          </tr>
        `
        )
        .join("");
    } catch (err) {
      showError(err);
    }
  }

  async function initPresets() {
    try {
      const data = await apiFetch("/samples/bonds?limit=10");
      state.presets = data.presets || [];
      const sel = $("preset-select");
      state.presets.forEach((p, idx) => {
        const opt = document.createElement("option");
        opt.value = String(idx);
        opt.textContent = p.label;
        sel.appendChild(opt);
      });
      sel.addEventListener("change", () => {
        if (sel.value === "") return;
        const p = state.presets[Number(sel.value)];
        const ts = p.term_sheet;
        $("ts-id").value = ts.identifier;
        $("ts-currency").value = ts.currency;
        $("ts-face").value = ts.face_value;
        $("ts-coupon").value = (ts.coupon_rate * 100.0).toFixed(4);
        $("ts-freq").value = String(ts.frequency);
        $("ts-daycount").value = ts.day_count;
        $("ts-issue").value = ts.issue_date;
        $("ts-maturity").value = ts.maturity_date;
        $("ts-first-cpn").value = ts.first_coupon_date || "";
        $("ts-last-reg").value = ts.last_regular_date || "";
        $("ts-bdc").value = ts.business_day_convention;
        $("ts-eom").checked = Boolean(ts.end_of_month);
        $("ts-settlement").value = p.settlement_date;
        $("ts-yield").value = (p.yield_value * 100.0).toFixed(4);
        calculatePricer();
      });
    } catch (_) {
      // Ignore preset load error if offline
    }
  }

  function init() {
    initTheme();
    initNav();
    initSolveToggle();
    initBatch();
    initElasticity();

    $("pricer-form").addEventListener("submit", (e) => {
      e.preventDefault();
      calculatePricer();
    });
    $("btn-copy-json").addEventListener("click", () => {
      if (state.lastResult) navigator.clipboard?.writeText(JSON.stringify(state.lastResult, null, 2));
    });
    $("btn-export-cf-csv").addEventListener("click", exportCashFlowsCsv);
    $("btn-refresh-risk").addEventListener("click", loadRiskScreen);
    $("risk-shock-slider").addEventListener("input", () => {
      const bp = Number($("risk-shock-slider").value);
      $("risk-shock-label").textContent = (bp >= 0 ? "+" : "") + bp + " bp";
    });
    $("risk-shock-slider").addEventListener("change", loadRiskScreen);
    $("curve-interp-select").addEventListener("change", loadSampleCurve);
    $("btn-price-curve").addEventListener("click", priceOnCurve);
    $("btn-calc-zspread").addEventListener("click", solveZSpread);
    $("btn-run-verify").addEventListener("click", runVerification);

    initPresets();
    loadSampleCurve();
    calculatePricer();
    loadDemandElasticity();
  }

  document.addEventListener("DOMContentLoaded", init);
})();
