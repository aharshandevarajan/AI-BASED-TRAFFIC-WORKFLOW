let trafficChart;
const historySize = 30;
const pollIntervalMs = 3000;
let pollHandle = null;

const state = {
  labels: [],
  avgVehicleCounts: [],
  highHotspots: [],
};

let map;
let hotspotLayer;
const events = [];
const maxEvents = 8;
let selectedCity = "Bangalore";
let lastPayload = null;

function mapCongestionToNumeric(level) {
  if (level === "high") return 3;
  if (level === "medium") return 2;
  if (level === "low") return 1;
  return 0;
}

function mapCongestionToColor(level) {
  if (level === "high") return "#ef4444";
  if (level === "medium") return "#eab308";
  if (level === "low") return "#22c55e";
  return "#6b7280";
}

function formatMinutesToHHMM(totalMinutes) {
  const h = Math.floor(totalMinutes / 60) % 24;
  const m = totalMinutes % 60;
  return `${String(h).padStart(2, "0")}:${String(m).padStart(2, "0")}`;
}

function confidenceFromProbs(probs) {
  if (!Array.isArray(probs) || probs.length === 0) return null;
  const max = Math.max(...probs.map((x) => Number(x) || 0));
  return Math.round(max * 100);
}

function escapeHtml(str) {
  return String(str)
    .replaceAll("&", "&amp;")
    .replaceAll("<", "&lt;")
    .replaceAll(">", "&gt;")
    .replaceAll('"', "&quot;")
    .replaceAll("'", "&#039;");
}

function addEvent(title, body) {
  const item = {
    id: `${Date.now()}-${Math.random().toString(16).slice(2)}`,
    time: new Date().toLocaleTimeString(),
    title,
    body,
  };
  events.unshift(item);
  if (events.length > maxEvents) events.pop();
  renderEvents();
}

function renderEvents() {
  const list = document.getElementById("events-list");
  if (!list) return;
  list.innerHTML = events
    .map(
      (e) => `
      <li class="event">
        <div class="event-top">
          <span>${escapeHtml(e.title)}</span>
          <span class="event-time">${e.time}</span>
        </div>
        <div class="event-body">${escapeHtml(e.body)}</div>
      </li>
    `
    )
    .join("");

  const countEl = document.getElementById("events-count");
  if (countEl) countEl.textContent = `${events.length} event${events.length === 1 ? "" : "s"}`;
}

async function checkBackend() {
  const el = document.getElementById("backend-status");
  try {
    const res = await fetch("/api/status");
    const data = await res.json();
    if (data.status === "ok") {
      el.textContent = data.model_loaded ? "Backend ready (AI enabled)" : "Backend ready (demo mode)";
      el.classList.add("status-ok");
      el.classList.remove("status-error");

      const modeEl = document.getElementById("system-mode");
      if (modeEl) modeEl.textContent = data.model_loaded ? "AI MODE: LSTM" : "DEMO MODE: RULES";

      const aiEl = document.getElementById("ai-coverage");
      if (aiEl) aiEl.textContent = data.model_loaded ? "LSTM ON" : "RULE ONLY";

      const select = document.getElementById("city-select");
      if (select && Array.isArray(data.cities) && data.cities.length) {
        const current = select.value || selectedCity;
        select.innerHTML = data.cities
          .map((c) => `<option value="${escapeHtml(c)}">${escapeHtml(c)}</option>`)
          .join("");
        select.value = data.cities.includes(current) ? current : data.cities[0];
        selectedCity = select.value;
      }
    } else {
      el.textContent = "Backend error";
      el.classList.add("status-error");
      el.classList.remove("status-ok");
    }
  } catch (e) {
    el.textContent = "Backend not reachable";
    el.classList.add("status-error");
    el.classList.remove("status-ok");
  }
}

function initChart() {
  const ctx = document.getElementById("trafficChart").getContext("2d");
  trafficChart = new Chart(ctx, {
    type: "line",
    data: {
      labels: state.labels,
      datasets: [
        {
          label: "Avg Vehicle Count (All Hotspots)",
          data: state.avgVehicleCounts,
          borderColor: "#22c55e",
          backgroundColor: "rgba(34, 197, 94, 0.15)",
          tension: 0.3,
          yAxisID: "y",
        },
        {
          label: "High Congestion Hotspots",
          data: state.highHotspots,
          borderColor: "#ef4444",
          backgroundColor: "rgba(239, 68, 68, 0.12)",
          borderDash: [4, 4],
          tension: 0.3,
          yAxisID: "y1",
        },
      ],
    },
    options: {
      responsive: true,
      scales: {
        y: {
          type: "linear",
          position: "left",
          title: { display: true, text: "Avg Vehicles" },
          ticks: { color: "#9ca3af" },
          grid: { color: "rgba(55,65,81,0.5)" },
        },
        y1: {
          type: "linear",
          position: "right",
          title: { display: true, text: "# High Hotspots" },
          min: 0,
          max: 8,
          ticks: {
            stepSize: 1,
            color: "#9ca3af",
          },
          grid: { drawOnChartArea: false },
        },
        x: {
          ticks: { color: "#9ca3af" },
          grid: { color: "rgba(31,41,55,0.5)" },
        },
      },
      plugins: {
        legend: {
          labels: { color: "#e5e7eb" },
        },
      },
    },
  });
}

function initMap() {
  const mapEl = document.getElementById("map");
  if (!mapEl || typeof L === "undefined") return;

  const center = [12.9716, 77.5946];
  map = L.map("map", { zoomControl: false }).setView(center, 12);
  L.tileLayer("https://{s}.tile.openstreetmap.org/{z}/{x}/{y}.png", {
    maxZoom: 19,
    attribution: '&copy; OpenStreetMap contributors',
  }).addTo(map);

  hotspotLayer = L.layerGroup().addTo(map);
}

function pushHistoryPoint(label, avgVehicles, highCount) {
  state.labels.push(label);
  state.avgVehicleCounts.push(avgVehicles);
  state.highHotspots.push(highCount);

  if (state.labels.length > historySize) {
    state.labels.shift();
    state.avgVehicleCounts.shift();
    state.highHotspots.shift();
  }

  if (trafficChart) {
    trafficChart.update();
  }
}

function minutesToCountdownText(minutesToEvent) {
  const m = Number(minutesToEvent);
  if (!Number.isFinite(m)) return "—";
  if (m === 0) return "Starting now";
  if (m < 0) return `${Math.abs(m)} min since start`;
  return `${m} min to start`;
}

function trafficLightHtml(activeState) {
  const s = String(activeState || "").toLowerCase();
  const on = { red: s === "red", yellow: s === "yellow", green: s === "green" };
  return `
    <div class="tlight" title="Signal state: ${escapeHtml(s || "-")}">
      <span class="tbulb red ${on.red ? "on" : ""}"></span>
      <span class="tbulb yellow ${on.yellow ? "on" : ""}"></span>
      <span class="tbulb green ${on.green ? "on" : ""}"></span>
    </div>
  `;
}

function renderHotspots(payload) {
  const cards = document.getElementById("hotspot-cards");
  const rows = document.getElementById("hotspot-rows");
  const summary = document.getElementById("hotspot-summary");
  if (!cards || !rows) return;

  const hs = Array.isArray(payload.hotspots) ? payload.hotspots : [];
  if (summary) summary.textContent = `${hs.length} hotspots • Updated ${new Date(payload.timestamp).toLocaleTimeString()}`;

  const cardHtml = hs
    .map((h) => {
      const level = String(h.prediction?.congestion || "unknown");
      const color = mapCongestionToColor(level);
      const sig = h.signal || {};
      const coord = h.coordination?.group ? `${h.coordination.group} (+${h.coordination.green_bonus}s)` : "—";
      const surge = Number(h.surge_factor || 1).toFixed(2);
      return `
      <div class="hotspot-card">
        <div class="hotspot-top">
          <div class="hotspot-name">${escapeHtml(h.name || h.id)}</div>
          <div class="hotspot-badge" style="background:${color}22;border-color:${color}66;color:${color}">
            ${escapeHtml(level.toUpperCase())}
          </div>
        </div>
        <div class="hotspot-kpis">
          <div class="hk">
            <div class="hk-label">Vehicles</div>
            <div class="hk-val">${Number(h.current?.vehicle_count ?? "-")}</div>
          </div>
          <div class="hk">
            <div class="hk-label">Signal</div>
            <div class="hk-val hk-signal">
              ${trafficLightHtml(sig.state)}
              <span>${escapeHtml(String(sig.state || "-").toUpperCase())}</span>
            </div>
          </div>
          <div class="hk">
            <div class="hk-label">Timing</div>
            <div class="hk-val">${Number(sig.green ?? "-")}s G</div>
          </div>
        </div>
        <div class="hotspot-sub">
          <span>Mode: <strong>${escapeHtml(String(h.prediction?.used || "-"))}</strong></span>
          <span>Coord: <strong>${escapeHtml(coord)}</strong></span>
          <span>Surge: <strong>${escapeHtml(surge)}×</strong></span>
        </div>
      </div>
    `;
    })
    .join("");
  cards.innerHTML = cardHtml;

  const rowsHtml = hs
    .map((h) => {
      const level = String(h.prediction?.congestion || "unknown");
      const color = mapCongestionToColor(level);
      const sig = h.signal || {};
      const coord = h.coordination?.group ? `${h.coordination.group} (+${h.coordination.green_bonus}s)` : "—";
      const emg = h.emergency ? "EMERGENCY" : "NORMAL";
      return `
      <tr>
        <td>${escapeHtml(h.name || h.id)}</td>
        <td>${Number(h.current?.vehicle_count ?? "-")}</td>
        <td><span class="tag" style="border-color:${color}77;color:${color}">${escapeHtml(level.toUpperCase())}</span></td>
        <td>
          <span class="table-signal">
            ${trafficLightHtml(sig.state)}
            <span>${Number(sig.green ?? "-")} / ${Number(sig.yellow ?? "-")} / ${Number(sig.red ?? "-")} (${escapeHtml(
              String(sig.state || "-")
            )})</span>
          </span>
        </td>
        <td>${escapeHtml(String(h.prediction?.used || "-"))} • ${escapeHtml(emg)}</td>
        <td>${escapeHtml(coord)}</td>
      </tr>
    `;
    })
    .join("");
  rows.innerHTML = rowsHtml;
}

function renderEventsAndAlerts(payload) {
  const alerts = payload.events?.alerts || [];
  const alertsCount = document.getElementById("alerts-count");
  const alertsSummary = document.getElementById("alerts-summary");
  if (alertsCount) alertsCount.textContent = `${alerts.length}`;
  if (alertsSummary) {
    alertsSummary.textContent = alerts.length
      ? `Top: ${alerts[0].event} near ${alerts[0].location} (${minutesToCountdownText(alerts[0].minutes_to_event)})`
      : "No active alerts";
  }

  // Separate alert banner + affected hotspots section
  const banner = document.getElementById("event-banner");
  const bannerTitle = document.getElementById("event-banner-title");
  const bannerSub = document.getElementById("event-banner-sub");
  const bannerPill = document.getElementById("event-banner-pill");
  const affectedEl = document.getElementById("affected-hotspots");

  const topAlert = Array.isArray(alerts) && alerts.length ? alerts[0] : null;
  const topExpected = topAlert ? String(topAlert.expected_congestion || "medium") : "low";
  const topColor = mapCongestionToColor(topExpected);

  if (banner && bannerTitle && bannerSub && bannerPill) {
    banner.classList.remove("hot", "warm");
    bannerPill.classList.remove("red", "yellow");

    if (!topAlert) {
      bannerTitle.textContent = "No verified events detected";
      bannerSub.textContent = "Monitoring trusted sources for match / concert / festival / protest / crowd signals.";
      bannerPill.textContent = "STANDBY";
    } else {
      const countdown = minutesToCountdownText(topAlert.minutes_to_event);
      bannerTitle.textContent = `⚠ Event Detected: ${topAlert.event} near ${topAlert.location}`;
      bannerSub.textContent = `Time ${topAlert.time} • ${countdown} • Source: ${topAlert.source} • Expected: ${String(
        topAlert.expected_congestion
      ).toUpperCase()}`;

      const pillText =
        String(topAlert.expected_congestion).toLowerCase() === "high"
          ? "HIGH RISK"
          : String(topAlert.expected_congestion).toLowerCase() === "medium"
            ? "ELEVATED"
            : "NORMAL";
      bannerPill.textContent = pillText;
      bannerPill.style.borderColor = `${topColor}aa`;
      bannerPill.style.color = topColor;

      if (String(topAlert.expected_congestion).toLowerCase() === "high") {
        banner.classList.add("hot");
        bannerPill.classList.add("red");
      } else if (String(topAlert.expected_congestion).toLowerCase() === "medium") {
        banner.classList.add("warm");
        bannerPill.classList.add("yellow");
      }
    }
  }

  if (affectedEl) {
    const hs = Array.isArray(payload.hotspots) ? payload.hotspots : [];
    const affected = hs
      .filter((h) => Boolean(h.event_impact?.affected))
      .slice(0, 10)
      .map((h) => {
        const lvl = String(h.future?.congestion || h.prediction?.congestion || "low");
        const c = mapCongestionToColor(lvl);
        return `<span class="chip" title="Future: ${escapeHtml(lvl)}"><span class="dot" style="background:${c}"></span>${escapeHtml(
          h.name || h.id
        )}</span>`;
      })
      .join("");
    affectedEl.innerHTML = affected || `<span class="chip"><span class="dot"></span>No hotspots affected</span>`;
  }

  const futureCityEl = document.getElementById("future-city-level");
  const verifiedCountEl = document.getElementById("verified-event-count");
  const eventCardsEl = document.getElementById("event-alert-cards");
  if (verifiedCountEl) verifiedCountEl.textContent = String(alerts.length);

  if (futureCityEl) {
    const lvl = String(payload.forecast?.city_future_congestion || "--");
    futureCityEl.textContent = lvl.toUpperCase();
    futureCityEl.style.color = mapCongestionToColor(lvl.toLowerCase());
  }

  if (eventCardsEl) {
    const cards = Array.isArray(alerts)
      ? alerts.slice(0, 3).map((a) => {
          const expected = String(a.expected_congestion || "medium");
          const color = mapCongestionToColor(expected);
          const conf = Number(a.historical?.confidence ?? 0);
          const kw = Array.isArray(a.keywords) ? a.keywords.join(", ") : "";
          return `
            <div class="event-alert">
              <div class="event-alert-top">
                <div class="event-alert-title">⚠ Event Detected: ${escapeHtml(a.event || "-")}</div>
                <div class="event-alert-pill" style="border-color:${color}77;color:${color}">${escapeHtml(
                  expected.toUpperCase()
                )}</div>
              </div>
              <div class="event-alert-body">
                Near <strong>${escapeHtml(a.location || "-")}</strong> • Time <strong>${escapeHtml(a.time || "-")}</strong>
              </div>
              <div class="event-alert-meta">
                <span>Trusted: <strong>${escapeHtml(String(a.source || "Verified"))}</strong></span>
                <span>Countdown: <strong>${escapeHtml(minutesToCountdownText(a.minutes_to_event))}</strong></span>
                <span>Type: <strong>${escapeHtml(String(a.type || "-"))}</strong></span>
                <span>Keywords: <strong>${escapeHtml(kw || "-")}</strong></span>
                <span>History confidence: <strong>${escapeHtml(Math.round(conf * 100) + "%")}</strong></span>
              </div>
            </div>
          `;
        })
      : [];
    eventCardsEl.innerHTML = cards.join("");
  }

  const countEl = document.getElementById("events-count");
  if (countEl) countEl.textContent = `${events.length} event${events.length === 1 ? "" : "s"}`;

  // push operator feed items from alerts/coordination
  if (Array.isArray(alerts) && alerts.length) {
    const top = alerts[0];
    addEvent(
      `Event detected near ${top.location}`,
      `${top.event} • ${minutesToCountdownText(top.minutes_to_event)} • Source: ${top.source} • Expected: ${String(
        top.expected_congestion
      ).toUpperCase()}`
    );
  }

  const groups = payload.coordination?.groups || [];
  if (Array.isArray(groups) && groups.length) {
    addEvent(
      "Signal coordination active",
      `${groups.length} sync group(s) created: ${groups.map((g) => g.group).join(", ")}`
    );
  }
}

function updateMap(payload) {
  if (!map || !hotspotLayer || typeof L === "undefined") return;
  const center = payload.map?.center;
  const zoom = payload.map?.zoom;
  if (center && Number.isFinite(center.lat) && Number.isFinite(center.lng) && Number.isFinite(zoom)) {
    map.setView([center.lat, center.lng], zoom, { animate: false });
  }

  hotspotLayer.clearLayers();
  const hs = Array.isArray(payload.hotspots) ? payload.hotspots : [];
  hs.forEach((h) => {
    const level = String(h.prediction?.congestion || "unknown");
    const color = mapCongestionToColor(level);
    const sig = h.signal || {};
    const impacted = Boolean(h.event_impact?.affected);
    const future = String(h.future?.congestion || level);
    const futureColor = mapCongestionToColor(future);
    const popup = `${escapeHtml(h.name || h.id)}<br/>Vehicles: ${Number(
      h.current?.vehicle_count ?? "-"
    )}<br/>Pred: <b style="color:${color}">${escapeHtml(level.toUpperCase())}</b><br/>Future(45m): <b style="color:${futureColor}">${escapeHtml(
      future.toUpperCase()
    )}</b><br/>Signal: ${escapeHtml(
      String(sig.state || "-").toUpperCase()
    )} • Green ${Number(sig.green ?? "-")}s${impacted ? "<br/><b>⚠ Event impact zone</b>" : ""}`;

    L.circleMarker([h.lat, h.lng], {
      radius: impacted ? 12 : 9,
      color,
      weight: impacted ? 3 : 2,
      fillColor: color,
      fillOpacity: 0.35,
    })
      .addTo(hotspotLayer)
      .bindPopup(popup);
  });

  const mapBadge = document.getElementById("map-badge");
  if (mapBadge) mapBadge.textContent = `City: ${payload.city || "—"}`;
}

function renderCitySummary(payload) {
  const hs = Array.isArray(payload.hotspots) ? payload.hotspots : [];
  const counts = { low: 0, medium: 0, high: 0 };
  let avgVehicles = 0;
  let highCount = 0;

  hs.forEach((h) => {
    const lvl = String(h.prediction?.congestion || "");
    if (lvl in counts) counts[lvl] += 1;
    if (lvl === "high") highCount += 1;
    avgVehicles += Number(h.current?.vehicle_count || 0);
  });
  avgVehicles = hs.length ? Math.round(avgVehicles / hs.length) : 0;

  const dominant = counts.high ? "high" : counts.medium ? "medium" : "low";
  const cityCong = document.getElementById("city-congestion");
  if (cityCong) {
    cityCong.textContent = dominant.toUpperCase();
    cityCong.style.color = mapCongestionToColor(dominant);
  }
  const breakdown = document.getElementById("city-breakdown");
  if (breakdown) breakdown.textContent = `LOW: ${counts.low} • MED: ${counts.medium} • HIGH: ${counts.high}`;

  const hsCount = document.getElementById("hotspot-count");
  if (hsCount) hsCount.textContent = `${hs.length}`;

  const simTime = document.getElementById("sim-time");
  if (simTime) simTime.textContent = payload.sim?.time_hhmm || formatMinutesToHHMM(payload.sim?.time_minutes || 0);

  pushHistoryPoint(new Date(payload.timestamp).toLocaleTimeString(), avgVehicles, highCount);

  const coordStatus = document.getElementById("coord-status");
  const coordDetail = document.getElementById("coord-detail");
  const groups = payload.coordination?.groups || [];
  if (coordStatus) coordStatus.textContent = Array.isArray(groups) && groups.length ? "ACTIVE" : "STANDBY";
  if (coordDetail) {
    coordDetail.textContent =
      Array.isArray(groups) && groups.length
        ? `${groups.length} sync group(s) • green bonuses applied`
        : "No sync groups • monitoring hotspots";
  }

  const refreshMode = document.getElementById("refresh-mode");
  if (refreshMode) refreshMode.textContent = pollHandle ? "LIVE" : "PAUSED";

  const notes = document.getElementById("operator-notes");
  if (notes) {
    const alertCount = payload.events?.count || 0;
    notes.textContent =
      alertCount > 0
        ? `Active alerts: ${alertCount}. Monitor hotspots near events and watch for coordination groups (SYNC) to clear queues.`
        : "No active event alerts. Monitor hotspots and synchronize signals when multiple nearby locations go HIGH.";
  }

  // small, low-noise ops feed item
  addEvent("Control room update", `Avg vehicles: ${avgVehicles} • High hotspots: ${highCount} • City: ${payload.city}`);
}

async function pollControlRoom() {
  try {
    const res = await fetch(`/api/control_room?city=${encodeURIComponent(selectedCity)}`);
    const data = await res.json();
    lastPayload = data;
    renderCitySummary(data);
    renderHotspots(data);
    updateMap(data);
    renderEventsAndAlerts(data);
  } catch (e) {
    console.error("Control room error", e);
  }
}

function toggleSimulation() {
  const btn = document.getElementById("toggle-sim");
  if (pollHandle) {
    clearInterval(pollHandle);
    pollHandle = null;
    btn.innerHTML = '<i class="fa-solid fa-tower-broadcast"></i> Start Live Feed';
  } else {
    pollControlRoom();
    pollHandle = setInterval(pollControlRoom, pollIntervalMs);
    btn.innerHTML = '<i class="fa-solid fa-pause"></i> Pause Live Feed';
  }

  const refreshMode = document.getElementById("refresh-mode");
  if (refreshMode) refreshMode.textContent = pollHandle ? "LIVE" : "PAUSED";
}

window.addEventListener("DOMContentLoaded", () => {
  checkBackend();
  initChart();
  initMap();
  renderEvents();
  const toggleBtn = document.getElementById("toggle-sim");
  if (toggleBtn) toggleBtn.addEventListener("click", toggleSimulation);

  const citySelect = document.getElementById("city-select");
  if (citySelect) {
    selectedCity = citySelect.value || selectedCity;
    citySelect.addEventListener("change", () => {
      selectedCity = citySelect.value;
      // clear chart history on city switch for clarity
      state.labels.length = 0;
      state.avgVehicleCounts.length = 0;
      state.highHotspots.length = 0;
      if (trafficChart) trafficChart.update();

      addEvent("City changed", `Now monitoring ${selectedCity}`);
      pollControlRoom();
    });
  }

  // show first payload immediately (even if paused)
  pollControlRoom();
});

