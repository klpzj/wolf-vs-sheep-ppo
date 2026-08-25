const canvas = document.getElementById("gameCanvas");
const ctx = canvas.getContext("2d");
const statusEl = document.getElementById("connectionStatus");
const backendPill = document.getElementById("backendPill");
const statsGrid = document.getElementById("statsGrid");

const controls = {
  startBtn: document.getElementById("startBtn"),
  pauseBtn: document.getElementById("pauseBtn"),
  resetBtn: document.getElementById("resetBtn"),
  mode: document.getElementById("mode"),
  wolfSource: document.getElementById("wolfSource"),
  sheepSource: document.getElementById("sheepSource"),
  wolfCheckpoint: document.getElementById("wolfCheckpoint"),
  sheepCheckpoint: document.getElementById("sheepCheckpoint"),
  backend: document.getElementById("backend"),
  device: document.getElementById("device"),
  fps: document.getElementById("fps"),
  resetDelay: document.getElementById("resetDelay"),
  seed: document.getElementById("seed"),
  mapJson: document.getElementById("mapJson"),
  showRays: document.getElementById("showRays"),
  showTrails: document.getElementById("showTrails"),
  envWidth: document.getElementById("envWidth"),
  envHeight: document.getElementById("envHeight"),
  maxEpisodeSteps: document.getElementById("maxEpisodeSteps"),
  obstacleCount: document.getElementById("obstacleCount"),
  obstacleRadiusMin: document.getElementById("obstacleRadiusMin"),
  obstacleRadiusMax: document.getElementById("obstacleRadiusMax"),
  wolfMaxSpeed: document.getElementById("wolfMaxSpeed"),
  sheepMaxSpeed: document.getElementById("sheepMaxSpeed"),
  minSpawnDistance: document.getElementById("minSpawnDistance"),
  collisionBounce: document.getElementById("collisionBounce"),
  rayCount: document.getElementById("rayCount"),
  fovSectorCount: document.getElementById("fovSectorCount"),
  sensorRange: document.getElementById("sensorRange"),
  catchReward: document.getElementById("catchReward"),
  escapeReward: document.getElementById("escapeReward"),
  wolfTimeoutPenalty: document.getElementById("wolfTimeoutPenalty"),
};

let ws = null;
let localEnv = null;
let latestState = null;
let latestConfig = null;
let reconnectTimer = null;
let configDirty = false;
const pressed = new Set();
let lastInputPayload = "";
let inferError = null;
let requestSeq = 1;
let lastFrameTime = 0;
let stepAccumulator = 0;
const remoteActions = { wolf: [0, 0], sheep: [0, 0] };
const inferInFlight = { wolf: false, sheep: false };
let randomState = 0x12345678;

const statKeys = [
  ["Status", "status"],
  ["Episode", "episode"],
  ["Step", "step"],
  ["Distance", "distance"],
  ["Wolf return", "wolf_return"],
  ["Sheep return", "sheep_return"],
  ["Wolf", "wolf_actor"],
  ["Sheep", "sheep_actor"],
  ["Wolf action", "wolf_action"],
  ["Sheep action", "sheep_action"],
];

function connect() {
  const proto = window.location.protocol === "https:" ? "wss" : "ws";
  ws = new WebSocket(`${proto}://${window.location.host}/ws/infer`);
  statusEl.textContent = "Connecting";
  ws.onopen = () => {
    statusEl.textContent = "Connected";
    if (latestConfig) send({ type: "configure", config: latestConfig });
    if (latestConfig && configDirty) sendStart();
  };
  ws.onclose = () => {
    statusEl.textContent = "Disconnected";
    clearTimeout(reconnectTimer);
    reconnectTimer = setTimeout(connect, 900);
  };
  ws.onerror = () => {
    statusEl.textContent = "Socket error";
  };
  ws.onmessage = (event) => {
    const message = JSON.parse(event.data);
    if (message.type === "hello") {
      latestConfig = message.config;
      fillControls(message.config);
      inferError = message.error || null;
      initLocalEnv(message.config);
      configDirty = false;
    } else if (message.type === "configured") {
      latestConfig = message.config || latestConfig;
      inferError = message.error || null;
      if (latestConfig) {
        fillControls(latestConfig);
        initLocalEnv(latestConfig);
      }
    } else if (message.type === "action") {
      if (message.role === "wolf" || message.role === "sheep") {
        inferInFlight[message.role] = false;
        if (Array.isArray(message.action)) {
          remoteActions[message.role] = actionVec(message.action);
        }
      }
      inferError = message.error || null;
    }
  };
}

function send(message) {
  if (ws && ws.readyState === WebSocket.OPEN) {
    ws.send(JSON.stringify(message));
  }
}

function numberValue(input, fallback) {
  const value = Number(input.value);
  return Number.isFinite(value) ? value : fallback;
}

function intValue(input, fallback) {
  return Math.trunc(numberValue(input, fallback));
}

function buildConfig() {
  return {
    mode: controls.mode.value,
    wolf_source: controls.wolfSource.value,
    sheep_source: controls.sheepSource.value,
    wolf_checkpoint: controls.wolfCheckpoint.value,
    sheep_checkpoint: controls.sheepCheckpoint.value,
    backend: controls.backend.value,
    device: controls.device.value,
    fps: intValue(controls.fps, 60),
    reset_delay_frames: intValue(controls.resetDelay, 45),
    seed: intValue(controls.seed, 42),
    map_json: controls.mapJson.value,
    show_rays: controls.showRays.checked,
    show_trails: controls.showTrails.checked,
    env_config: {
      width: intValue(controls.envWidth, 100),
      height: intValue(controls.envHeight, 100),
      max_episode_steps: intValue(controls.maxEpisodeSteps, 500),
      obstacle_count: intValue(controls.obstacleCount, 0),
      obstacle_radius_min: numberValue(controls.obstacleRadiusMin, 10),
      obstacle_radius_max: numberValue(controls.obstacleRadiusMax, 20),
      wolf_max_speed: numberValue(controls.wolfMaxSpeed, 10),
      sheep_max_speed: numberValue(controls.sheepMaxSpeed, 8.03),
      min_spawn_distance: numberValue(controls.minSpawnDistance, 50),
      collision_bounce: numberValue(controls.collisionBounce, 0),
    },
    obs_config: {
      ray_count: intValue(controls.rayCount, 16),
      fov_sector_count: intValue(controls.fovSectorCount, 16),
      sensor_range: numberValue(controls.sensorRange, 180),
    },
    reward_config: {
      catch_reward: numberValue(controls.catchReward, 60),
      escape_reward: numberValue(controls.escapeReward, 25),
      wolf_timeout_penalty: numberValue(controls.wolfTimeoutPenalty, -8),
    },
  };
}

function actionVec(value) {
  const source = Array.isArray(value) ? value : [];
  let x = Number(source[0] ?? 0);
  let y = Number(source[1] ?? 0);
  x = Number.isFinite(x) ? x : 0;
  y = Number.isFinite(y) ? y : 0;
  const norm = Math.hypot(x, y);
  if (norm > 1) {
    x /= norm;
    y /= norm;
  }
  return [x, y];
}

function initLocalEnv(config) {
  if (!window.WvsLocalEnv) {
    inferError = "local Web environment is not loaded";
    return;
  }
  latestConfig = config;
  localEnv = new window.WvsLocalEnv(config);
  remoteActions.wolf = [0, 0];
  remoteActions.sheep = [0, 0];
  inferInFlight.wolf = false;
  inferInFlight.sheep = false;
  randomState = Number(config?.seed ?? 42) >>> 0;
  latestState = localEnv.snapshot(inferError);
  backendPill.textContent = "web-local";
  renderStats(latestState.stats || {}, latestState.error);
  requestInferenceForAiRoles(true);
}

function fillControls(config) {
  if (!config) return;
  controls.mode.value = config.mode || "human-wolf";
  controls.wolfSource.value = config.wolf_source || "checkpoint";
  controls.sheepSource.value = config.sheep_source || "checkpoint";
  controls.wolfCheckpoint.value = config.wolf_checkpoint || "";
  controls.sheepCheckpoint.value = config.sheep_checkpoint || "";
  controls.backend.value = config.backend || "python";
  controls.device.value = config.device || "auto";
  controls.fps.value = config.fps ?? 60;
  controls.resetDelay.value = config.reset_delay_frames ?? 45;
  controls.seed.value = config.seed ?? 42;
  controls.mapJson.value = config.map_json || "";
  controls.showRays.checked = Boolean(config.show_rays);
  controls.showTrails.checked = Boolean(config.show_trails);
  const env = config.env_config || {};
  controls.envWidth.value = env.width ?? 100;
  controls.envHeight.value = env.height ?? 100;
  controls.maxEpisodeSteps.value = env.max_episode_steps ?? 500;
  controls.obstacleCount.value = env.obstacle_count ?? 0;
  controls.obstacleRadiusMin.value = env.obstacle_radius_min ?? 10;
  controls.obstacleRadiusMax.value = env.obstacle_radius_max ?? 20;
  controls.wolfMaxSpeed.value = env.wolf_max_speed ?? 10;
  controls.sheepMaxSpeed.value = env.sheep_max_speed ?? 8.03;
  controls.minSpawnDistance.value = env.min_spawn_distance ?? 50;
  controls.collisionBounce.value = env.collision_bounce ?? 0;
  const obs = config.obs_config || {};
  controls.rayCount.value = obs.ray_count ?? 16;
  controls.fovSectorCount.value = obs.fov_sector_count ?? 16;
  controls.sensorRange.value = obs.sensor_range ?? 180;
  const reward = config.reward_config || {};
  controls.catchReward.value = reward.catch_reward ?? 60;
  controls.escapeReward.value = reward.escape_reward ?? 25;
  controls.wolfTimeoutPenalty.value = reward.wolf_timeout_penalty ?? -8;
}

function sendStart() {
  configDirty = false;
  const config = buildConfig();
  initLocalEnv(config);
  send({ type: "configure", config });
  releaseControlFocus();
}

function sendCommand(name, value = null) {
  if (localEnv) {
    localEnv.command(name, value);
    latestState = localEnv.snapshot(inferError);
    renderStats(latestState.stats || {}, latestState.error);
  }
  releaseControlFocus();
}

function renderStats(stats, error) {
  const cards = statKeys
    .map(([label, key]) => {
      const raw = stats[key];
      const value = typeof raw === "number" ? raw.toFixed(key.includes("return") || key === "distance" ? 2 : 0) : (raw ?? "-");
      return `<div class="stat-card"><span>${label}</span><strong title="${value}">${value}</strong></div>`;
    })
    .join("");
  statsGrid.innerHTML = error
    ? `<div class="stat-card"><span>Error</span><strong title="${error}">${error}</strong></div>${cards}`
    : cards;
}

function actionFromKeys(role) {
  let x = 0;
  let y = 0;
  if (role === "wolf") {
    x += keyDown("ArrowRight") ? 1 : 0;
    x -= keyDown("ArrowLeft") ? 1 : 0;
    y += keyDown("ArrowDown") ? 1 : 0;
    y -= keyDown("ArrowUp") ? 1 : 0;
  } else {
    x += keyDown("KeyD", "d", "68") ? 1 : 0;
    x -= keyDown("KeyA", "a", "65") ? 1 : 0;
    y += keyDown("KeyS", "s", "83") ? 1 : 0;
    y -= keyDown("KeyW", "w", "87") ? 1 : 0;
  }
  const norm = Math.hypot(x, y);
  if (norm > 1) {
    x /= norm;
    y /= norm;
  }
  return [x, y];
}

function keyDown(...keys) {
  return keys.some((key) => pressed.has(key));
}

function eventKeys(event) {
  const keys = [];
  if (event.code) keys.push(event.code);
  if (event.key) keys.push(String(event.key).toLowerCase());
  const legacyCode = event.keyCode || event.which;
  if (legacyCode) keys.push(String(legacyCode));
  return keys;
}

function isControlKey(event) {
  return eventKeys(event).some((key) =>
    [
      "ArrowLeft",
      "ArrowRight",
      "ArrowUp",
      "ArrowDown",
      "arrowleft",
      "arrowright",
      "arrowup",
      "arrowdown",
      "Space",
      " ",
      "spacebar",
      "w",
      "a",
      "s",
      "d",
      "KeyW",
      "KeyA",
      "KeyS",
      "KeyD",
      "87",
      "65",
      "83",
      "68",
    ].includes(key)
  );
}

function isTextEditingTarget(target) {
  if (target instanceof HTMLTextAreaElement) return true;
  if (target instanceof HTMLInputElement) {
    return !["button", "checkbox", "radio", "range", "submit", "reset"].includes(target.type);
  }
  return Boolean(target?.isContentEditable);
}

function releaseControlFocus() {
  const active = document.activeElement;
  if (active && active !== document.body && typeof active.blur === "function") {
    active.blur();
  }
  const selection = window.getSelection?.();
  if (selection) {
    selection.removeAllRanges();
  }
}

function sendInput(force = false) {
  const encoded = JSON.stringify({ wolf: actionFromKeys("wolf"), sheep: actionFromKeys("sheep") });
  if (force || encoded !== lastInputPayload) {
    lastInputPayload = encoded;
  }
}

function currentActions() {
  if (!localEnv) return { wolf: [0, 0], sheep: [0, 0] };
  const sources = localEnv.effectiveSources();
  return {
    wolf: actionForSource("wolf", sources.wolf),
    sheep: actionForSource("sheep", sources.sheep),
  };
}

function actionForSource(role, source) {
  if (source === "human") return actionFromKeys(role);
  if (source === "random") return randomAction();
  return remoteActions[role];
}

function randomAction() {
  const angle = randomUnit() * Math.PI * 2;
  const radius = Math.sqrt(randomUnit());
  return [Math.cos(angle) * radius, Math.sin(angle) * radius];
}

function randomUnit() {
  randomState = (randomState + 0x6d2b79f5) >>> 0;
  let t = randomState;
  t = Math.imul(t ^ (t >>> 15), t | 1);
  t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
  return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
}

function requestInferenceForAiRoles(force = false) {
  if (!localEnv || !ws || ws.readyState !== WebSocket.OPEN) return;
  const sources = localEnv.effectiveSources();
  for (const role of ["wolf", "sheep"]) {
    const source = sources[role];
    if (source === "human") continue;
    if (source === "random") continue;
    if (!force && inferInFlight[role]) continue;
    inferInFlight[role] = true;
    send({
      type: "infer",
      request_id: requestSeq++,
      role,
      source,
      obs: Array.from(localEnv.buildObservation(role)),
    });
  }
}

function scaleForWorld(render) {
  const side = Math.min(canvas.width, canvas.height);
  const panel = Math.max(190, Math.round(canvas.width * 0.25));
  const worldAreaW = canvas.width - panel;
  const worldAreaH = canvas.height;
  const scale = Math.min(worldAreaW / Math.max(1, render.width), worldAreaH / Math.max(1, render.height));
  const ox = (worldAreaW - render.width * scale) / 2;
  const oy = (worldAreaH - render.height * scale) / 2;
  return { scale, ox, oy, worldAreaW, worldAreaH, panelX: worldAreaW, panelW: panel, side };
}

function sx(x, view) {
  return view.ox + x * view.scale;
}

function sy(y, view) {
  return view.oy + y * view.scale;
}

function draw() {
  requestAnimationFrame(draw);
  const now = performance.now();
  if (!lastFrameTime) lastFrameTime = now;
  const dt = Math.min(250, now - lastFrameTime);
  lastFrameTime = now;
  tickLocal(dt);
  const state = latestState;
  ctx.clearRect(0, 0, canvas.width, canvas.height);
  if (!state) {
    ctx.fillStyle = "#ece8db";
    ctx.fillRect(0, 0, canvas.width, canvas.height);
    ctx.fillStyle = "#232829";
    ctx.font = "18px system-ui";
    ctx.fillText("Connecting to game session...", 28, 44);
    return;
  }
  const render = state.render;
  const stats = state.stats || {};
  const view = scaleForWorld(render);
  drawWorld(render, view, state.trails || {});
  drawSidebar(stats, state.error, view);
}

function tickLocal(dtMs) {
  if (!localEnv) return;
  const fps = Math.max(5, Math.min(240, Number(localEnv.config?.fps || latestConfig?.fps || 60)));
  const stepMs = 1000 / fps;
  stepAccumulator += dtMs;
  const maxSteps = 5;
  let steps = 0;
  while (stepAccumulator >= stepMs && steps < maxSteps) {
    localEnv.advance(currentActions());
    requestInferenceForAiRoles();
    stepAccumulator -= stepMs;
    steps += 1;
  }
  if (steps >= maxSteps) stepAccumulator = 0;
  latestState = localEnv.snapshot(inferError);
  backendPill.textContent = latestState.stats?.backend || "web-local";
  renderStats(latestState.stats || {}, latestState.error);
}

function drawWorld(render, view, trails) {
  ctx.fillStyle = "#ece8db";
  ctx.fillRect(0, 0, view.worldAreaW, view.worldAreaH);
  drawGrid(render, view);
  if (localEnv?.config?.show_trails ?? latestConfig?.show_trails) drawTrails(trails, view);
  if (localEnv?.config?.show_rays ?? latestConfig?.show_rays) drawRays(render, view);
  for (const obstacle of render.obstacles || []) drawObstacle(obstacle, view);
  drawEntity(render.sheep, "sheep", view);
  drawEntity(render.wolf, "wolf", view);
  ctx.strokeStyle = "#4f493f";
  ctx.lineWidth = 3;
  ctx.strokeRect(sx(0, view), sy(0, view), render.width * view.scale, render.height * view.scale);
}

function drawGrid(render, view) {
  ctx.lineWidth = 1;
  for (let x = 0; x <= render.width; x += 50) {
    ctx.strokeStyle = (x / 50) % 2 === 0 ? "#ddd8c8" : "#d0cab8";
    ctx.beginPath();
    ctx.moveTo(sx(x, view), 0);
    ctx.lineTo(sx(x, view), view.worldAreaH);
    ctx.stroke();
  }
  for (let y = 0; y <= render.height; y += 50) {
    ctx.strokeStyle = (y / 50) % 2 === 0 ? "#ddd8c8" : "#d0cab8";
    ctx.beginPath();
    ctx.moveTo(0, sy(y, view));
    ctx.lineTo(view.worldAreaW, sy(y, view));
    ctx.stroke();
  }
}

function drawObstacle(obstacle, view) {
  const [x, y] = obstacle.pos;
  const r = Math.max(2, obstacle.radius * view.scale);
  ctx.fillStyle = "#5f5a54";
  ctx.beginPath();
  ctx.arc(sx(x, view) + 2, sy(y, view) + 3, r, 0, Math.PI * 2);
  ctx.fill();
  ctx.fillStyle = "#817b72";
  ctx.beginPath();
  ctx.arc(sx(x, view), sy(y, view), r, 0, Math.PI * 2);
  ctx.fill();
  ctx.fillStyle = "#aba599";
  ctx.beginPath();
  ctx.arc(sx(x, view) - r / 3, sy(y, view) - r / 3, Math.max(2, r / 3), 0, Math.PI * 2);
  ctx.fill();
}

function drawEntity(entity, role, view) {
  if (!entity) return;
  const [x, y] = entity.pos || [0, 0];
  const [vx, vy] = entity.vel || [0, 0];
  const r = Math.max(entity.radius * 2.1 * view.scale, role === "wolf" ? 7 : 6);
  const body = role === "wolf" ? "#e2483f" : "#4cc978";
  const ring = role === "wolf" ? "#781c22" : "#247348";
  ctx.save();
  ctx.globalAlpha = 0.22;
  ctx.fillStyle = body;
  ctx.beginPath();
  ctx.arc(sx(x, view), sy(y, view), r * 2.5, 0, Math.PI * 2);
  ctx.fill();
  ctx.restore();
  ctx.fillStyle = "#312d29";
  ctx.beginPath();
  ctx.arc(sx(x, view) + 2, sy(y, view) + 3, r, 0, Math.PI * 2);
  ctx.fill();
  ctx.fillStyle = body;
  ctx.beginPath();
  ctx.arc(sx(x, view), sy(y, view), r, 0, Math.PI * 2);
  ctx.fill();
  ctx.strokeStyle = ring;
  ctx.lineWidth = 2;
  ctx.stroke();
  if (Math.hypot(vx, vy) > 0.05) {
    ctx.beginPath();
    ctx.moveTo(sx(x, view), sy(y, view));
    ctx.lineTo(sx(x + vx * 3, view), sy(y + vy * 3, view));
    ctx.stroke();
  }
  ctx.fillStyle = ring;
  ctx.font = "11px system-ui";
  ctx.textAlign = "center";
  ctx.fillText(role === "wolf" ? "WOLF" : "SHEEP", sx(x, view), sy(y, view) - r - 8);
}

function drawTrails(trails, view) {
  for (const [role, points] of Object.entries(trails || {})) {
    if (!Array.isArray(points) || points.length < 2) continue;
    const color = role === "wolf" ? "226,72,63" : "76,201,120";
    ctx.lineWidth = 2;
    ctx.beginPath();
    points.forEach((p, idx) => {
      const x = sx(p[0], view);
      const y = sy(p[1], view);
      if (idx === 0) ctx.moveTo(x, y);
      else ctx.lineTo(x, y);
    });
    ctx.strokeStyle = `rgba(${color},0.42)`;
    ctx.stroke();
    points.forEach((p, idx) => {
      ctx.fillStyle = `rgba(${color},${0.12 + 0.58 * ((idx + 1) / points.length)})`;
      ctx.beginPath();
      ctx.arc(sx(p[0], view), sy(p[1], view), role === "wolf" ? 3 : 2, 0, Math.PI * 2);
      ctx.fill();
    });
  }
}

function drawRays(render, view) {
  for (const role of ["wolf", "sheep"]) {
    const entity = render[role];
    const ray = render.rays?.[role];
    if (!entity || !ray || !Array.isArray(ray.distances)) continue;
    const color = role === "wolf" ? "rgba(226,72,63,0.26)" : "rgba(76,201,120,0.24)";
    const [x, y] = entity.pos || [0, 0];
    ctx.strokeStyle = color;
    ctx.lineWidth = 1;
    ray.distances.forEach((dist, idx) => {
      const angle = (Math.PI * 2 * idx) / Math.max(1, ray.distances.length);
      ctx.beginPath();
      ctx.moveTo(sx(x, view), sy(y, view));
      ctx.lineTo(sx(x + Math.cos(angle) * dist, view), sy(y + Math.sin(angle) * dist, view));
      ctx.stroke();
    });
  }
}

function drawSidebar(stats, error, view) {
  ctx.fillStyle = "#24282a";
  ctx.fillRect(view.panelX, 0, view.panelW, canvas.height);
  ctx.strokeStyle = "#41494c";
  ctx.beginPath();
  ctx.moveTo(view.panelX, 0);
  ctx.lineTo(view.panelX, canvas.height);
  ctx.stroke();
  let y = 28;
  const x = view.panelX + 18;
  ctx.textAlign = "left";
  ctx.fillStyle = "#ffe5a6";
  ctx.font = "700 21px system-ui";
  ctx.fillText("Wolf vs Sheep", x, y);
  y += 28;
  ctx.fillStyle = error ? "#ff8d7d" : "#aab4b3";
  ctx.font = "13px system-ui";
  ctx.fillText(error || `${stats.mode_label || stats.mode || ""} | ${stats.backend || ""}`, x, y);
  y += 26;
  const rows = [
    ["Status", stats.status],
    ["Episode", stats.episode],
    ["Step", stats.step],
    ["FPS", stats.fps],
    ["Wolf return", fmt(stats.wolf_return)],
    ["Sheep return", fmt(stats.sheep_return)],
    ["Distance", fmt(stats.distance)],
    ["Last result", stats.last_result],
    ["Wolf", stats.wolf_actor],
    ["Sheep", stats.sheep_actor],
  ];
  for (const [key, value] of rows) {
    ctx.fillStyle = "#95a1a0";
    ctx.font = "12px system-ui";
    ctx.fillText(key, x, y);
    ctx.fillStyle = "#eef2ee";
    ctx.font = "13px system-ui";
    wrapText(String(value ?? "-"), x + 92, y, view.panelW - 112, 15);
    y += 22;
  }
}

function fmt(value) {
  const num = Number(value);
  return Number.isFinite(num) ? num.toFixed(2) : "-";
}

function wrapText(text, x, y, maxWidth, lineHeight) {
  const words = text.split(/\s+/);
  let line = "";
  for (const word of words) {
    const test = line ? `${line} ${word}` : word;
    if (ctx.measureText(test).width > maxWidth && line) {
      ctx.fillText(line, x, y);
      line = word;
      y += lineHeight;
    } else {
      line = test;
    }
  }
  ctx.fillText(line, x, y);
}

controls.startBtn.addEventListener("click", sendStart);
controls.pauseBtn.addEventListener("click", () => sendCommand("pause"));
controls.resetBtn.addEventListener("click", () => sendCommand("reset"));
canvas.addEventListener("pointerdown", releaseControlFocus);
controls.showRays.addEventListener("change", () => sendStart());
controls.showTrails.addEventListener("change", () => sendStart());

for (const element of Object.values(controls)) {
  if (element instanceof HTMLInputElement || element instanceof HTMLSelectElement) {
    element.addEventListener("change", () => {
      configDirty = true;
      if (element instanceof HTMLSelectElement || ["checkbox", "radio", "range"].includes(element.type)) {
        element.blur();
      }
    });
  }
}

function handleKeyDown(event) {
  if (event.__wvsHandledDown) return;
  event.__wvsHandledDown = true;
  if (isTextEditingTarget(event.target)) return;
  if (isControlKey(event)) {
    event.preventDefault();
  }
  if (event.code === "Space" && !event.repeat) sendCommand("pause");
  else if (event.code === "KeyR" && !event.repeat) sendCommand("reset");
  for (const key of eventKeys(event)) pressed.add(key);
  sendInput();
}

function handleKeyUp(event) {
  if (event.__wvsHandledUp) return;
  event.__wvsHandledUp = true;
  if (isTextEditingTarget(event.target)) return;
  for (const key of eventKeys(event)) pressed.delete(key);
  sendInput(true);
}

window.addEventListener("keydown", handleKeyDown, { capture: true });
document.addEventListener("keydown", handleKeyDown, { capture: true });
window.addEventListener("keyup", handleKeyUp, { capture: true });
document.addEventListener("keyup", handleKeyUp, { capture: true });

setInterval(() => sendInput(), 33);
connect();
draw();
