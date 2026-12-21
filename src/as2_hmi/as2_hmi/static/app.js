window.onerror = function(msg, src, line, col, err) {
  const e = document.getElementById('err');
  e.style.display = 'block';
  e.textContent = 'JS 错误: ' + msg + ' @' + (src || '').split('/').pop() + ':' + line;
};

const cv = document.getElementById('view');
const ctx = cv.getContext('2d');
let meta = null;
const mapImg = new Image();
let view = { cx: 2, cy: 3.8, ppm: 60 };
let cloud = [], path = [], trail = [];
let pose = null, goal = null, status = '', dist = null, speed = 0.5;
let points = [];
let recordMode = false;
let precisionMode = false;
let followMode = false;
let pointSig = '';
let floorSig = '';
let floorVersion = null;
let drag = null;
let userAdjusted = false;

const STATUS_META = {
  IDLE:         { label: '待命 IDLE',      cls: 'st-idle',  color: '#94a3b8' },
  READY:        { label: '就绪 READY',     cls: 'st-ready', color: '#38bdf8' },
  PLANNING:     { label: '规划中 PLAN',    cls: 'st-plan',  color: '#60a5fa' },
  MOVING:       { label: '导航中 MOVING',  cls: 'st-move',  color: '#38bdf8' },
  ALIGNING:     { label: '精调中 ALIGN',   cls: 'st-align', color: '#34d399' },
  ARRIVED:      { label: '已到达 ARRIVED', cls: 'st-ok',    color: '#10b981' },
  ELEVATOR:     { label: '乘梯中 ELEV',    cls: 'st-warn',  color: '#fbbf24' },
  RELOCALIZING: { label: '重定位 RELOC',   cls: 'st-warn',  color: '#fbbf24' },
  ESTOP:        { label: '急停 ESTOP',     cls: 'st-err',   color: '#ef4444' },
  NO_POSE:      { label: '无定位 NO_POSE', cls: 'st-err',   color: '#ef4444' },
};

function loadFloorMap(versionTag) {
  const q = versionTag != null ? ('?v=' + encodeURIComponent(versionTag)) : '';
  fetch('/map_meta.json' + q, { cache: 'no-store' }).then(r => {
    if (!r.ok) throw new Error('HTTP ' + r.status);
    return r.json();
  }).then(m => {
    meta = m;
    mapImg.src = '/map.png' + (q || '?v=4');
    fitView();
    draw();
    setTimeout(() => { if (!userAdjusted) { fitView(); draw(); } }, 300);
  }).catch(e => {
    console.error('meta', e);
    const el = document.getElementById('err');
    el.style.display = 'block';
    el.textContent = '地图元数据加载失败: ' + e;
  });
}

mapImg.onload = () => draw();
loadFloorMap(null);
setInterval(draw, 33);

function resize() {
  const r = cv.getBoundingClientRect();
  cv.width = Math.max(1, Math.floor(r.width));
  cv.height = Math.max(1, Math.floor(r.height));
  ctx.setTransform(1, 0, 0, 1, 0, 0);
}
window.addEventListener('resize', () => { resize(); draw(); });

function w2s(x, y) {
  return [(x - view.cx) * view.ppm + cv.width / 2, cv.height / 2 - (y - view.cy) * view.ppm];
}
function s2w(sx, sy) {
  return [view.cx + (sx - cv.width / 2) / view.ppm, view.cy - (sy - cv.height / 2) / view.ppm];
}
function fitView() {
  if (!meta) return;
  const W = cv.width, H = cv.height;
  view.cx = (meta.x0 + meta.x1) / 2;
  view.cy = (meta.y0 + meta.y1) / 2;
  view.ppm = Math.min(W / (meta.x1 - meta.x0), H / (meta.y1 - meta.y0)) * 0.90;
}

function zoomBy(factor) {
  userAdjusted = true;
  view.ppm = Math.max(5, Math.min(2000, view.ppm * factor));
  draw();
}

function roundRect(x, y, w, h, r) {
  ctx.beginPath();
  ctx.moveTo(x + r, y);
  ctx.arcTo(x + w, y, x + w, y + h, r);
  ctx.arcTo(x + w, y + h, x, y + h, r);
  ctx.arcTo(x, y + h, x, y, r);
  ctx.arcTo(x, y, x + w, y, r);
  ctx.closePath();
}

function draw() {
  const rr = cv.getBoundingClientRect();
  if (cv.width !== Math.floor(rr.width) || cv.height !== Math.floor(rr.height)) resize();
  if (followMode && pose && mode !== 'pan') {
    view.cx = pose.x;
    view.cy = pose.y;
  }
  const W = cv.width, H = cv.height;
  ctx.clearRect(0, 0, W, H);
  ctx.fillStyle = '#0b0f17';
  ctx.fillRect(0, 0, W, H);

  // grid
  ctx.strokeStyle = '#162033';
  ctx.lineWidth = 1;
  ctx.beginPath();
  const [wx0, wy1] = s2w(0, 0), [wx1, wy0] = s2w(W, H);
  for (let x = Math.floor(wx0); x <= Math.ceil(wx1); x++) {
    const [sx] = w2s(x, 0);
    ctx.moveTo(sx, 0); ctx.lineTo(sx, H);
  }
  for (let y = Math.floor(wy0); y <= Math.ceil(wy1); y++) {
    const [, sy] = w2s(0, y);
    ctx.moveTo(0, sy); ctx.lineTo(W, sy);
  }
  ctx.stroke();

  // static map
  if (meta && mapImg.complete && mapImg.naturalWidth) {
    const [sx, sy] = w2s(meta.x0, meta.y1);
    ctx.imageSmoothingEnabled = true;
    ctx.drawImage(mapImg, sx, sy, (meta.x1 - meta.x0) * view.ppm, (meta.y1 - meta.y0) * view.ppm);
  }

  // axes
  drawAxes();

  // cloud
  if (cloud.length) {
    ctx.fillStyle = 'rgba(56, 189, 248, 0.58)';
    for (const p of cloud) {
      const [sx, sy] = w2s(p[0], p[1]);
      ctx.fillRect(sx - 1, sy - 1, 2, 2);
    }
  }

  // trail
  if (trail.length > 1) {
    ctx.save();
    ctx.strokeStyle = 'rgba(16, 185, 129, 0.42)';
    ctx.lineWidth = 2;
    ctx.lineCap = 'round';
    ctx.lineJoin = 'round';
    ctx.beginPath();
    trail.forEach((p, i) => {
      const [sx, sy] = w2s(p[0], p[1]);
      i ? ctx.lineTo(sx, sy) : ctx.moveTo(sx, sy);
    });
    ctx.stroke();
    ctx.restore();
  }

  // path
  if (path.length > 1) {
    ctx.save();
    ctx.shadowColor = 'rgba(244, 63, 94, 0.5)';
    ctx.shadowBlur = 8;
    ctx.strokeStyle = '#fb7185';
    ctx.lineWidth = 3;
    ctx.lineCap = 'round';
    ctx.lineJoin = 'round';
    ctx.beginPath();
    path.forEach((p, i) => {
      const [sx, sy] = w2s(p[0], p[1]);
      i ? ctx.lineTo(sx, sy) : ctx.moveTo(sx, sy);
    });
    ctx.stroke();
    ctx.restore();
  }

  // waypoints
  for (const p of points) {
    const [sx, sy] = w2s(p.x, p.y);
    ctx.save();
    ctx.fillStyle = '#38bdf8';
    ctx.strokeStyle = '#0f172a';
    ctx.lineWidth = 1.5;
    ctx.beginPath();
    ctx.moveTo(sx, sy - 7);
    ctx.lineTo(sx + 7, sy);
    ctx.lineTo(sx, sy + 7);
    ctx.lineTo(sx - 7, sy);
    ctx.closePath();
    ctx.fill();
    ctx.stroke();
    ctx.font = '600 12px system-ui, sans-serif';
    ctx.strokeStyle = 'rgba(11, 15, 23, 0.9)';
    ctx.lineWidth = 3;
    ctx.strokeText(p.name, sx + 10, sy - 7);
    ctx.fillStyle = '#bae6fd';
    ctx.fillText(p.name, sx + 10, sy - 7);
    ctx.restore();
    if (p.yaw !== null && p.yaw !== undefined) {
      drawArrow(sx, sy, p.yaw * Math.PI / 180, '#7dd3fc', 20);
    }
  }

  // goal reticle + tolerance ring
  if (goal) {
    const [sx, sy] = w2s(goal.x, goal.y);
    const tolMeters = precisionMode ? 0.10 : 0.25;
    const tolColor = precisionMode ? '#10b981' : '#f59e0b';
    const tolFill = precisionMode ? 'rgba(16, 185, 129, 0.14)' : 'rgba(245, 158, 11, 0.10)';
    const tolR = Math.max(4, tolMeters * view.ppm);

    ctx.save();
    // dashed tolerance zone
    ctx.beginPath();
    ctx.arc(sx, sy, tolR, 0, Math.PI * 2);
    ctx.fillStyle = tolFill;
    ctx.fill();
    ctx.setLineDash([5, 4]);
    ctx.strokeStyle = tolColor;
    ctx.lineWidth = 1.8;
    ctx.stroke();
    ctx.setLineDash([]);

    // crisp target crosshairs
    ctx.shadowColor = tolColor;
    ctx.shadowBlur = 10;
    ctx.strokeStyle = '#fbbf24';
    ctx.lineWidth = 2;
    ctx.beginPath();
    ctx.moveTo(sx - 10, sy); ctx.lineTo(sx - 4, sy);
    ctx.moveTo(sx + 4, sy); ctx.lineTo(sx + 10, sy);
    ctx.moveTo(sx, sy - 10); ctx.lineTo(sx, sy - 4);
    ctx.moveTo(sx, sy + 4); ctx.lineTo(sx, sy + 10);
    ctx.stroke();
    ctx.beginPath();
    ctx.arc(sx, sy, 3, 0, Math.PI * 2);
    ctx.fillStyle = '#fbbf24';
    ctx.fill();
    ctx.restore();

    if (goal.yaw !== null && goal.yaw !== undefined) {
      const L = Math.max(28, 0.7 * view.ppm);
      drawArrow(sx, sy, goal.yaw, '#fbbf24', L);
      const hx = sx + Math.cos(-goal.yaw) * L, hy = sy + Math.sin(-goal.yaw) * L;
      ctx.fillStyle = '#fbbf24';
      ctx.beginPath();
      ctx.arc(hx, hy, 5, 0, Math.PI * 2);
      ctx.fill();
    }
  }

  // robot
  if (pose) drawRobot(pose);

  // telemetry topbar
  const sm = STATUS_META[status] || { label: status || '--', cls: 'st-idle', color: '#94a3b8' };
  const topBadge = document.getElementById('statusTop');
  topBadge.textContent = sm.label;
  topBadge.className = 'badge ' + sm.cls;
  document.getElementById('poseTop').textContent = pose
    ? `X ${pose.x.toFixed(2)}  Y ${pose.y.toFixed(2)}  ${(pose.yaw * 180 / Math.PI).toFixed(0)}°`
    : '等待位姿...';
  const poseEl = document.getElementById('pose');
  if (poseEl) {
    poseEl.textContent = pose
      ? `${pose.x.toFixed(2)}, ${pose.y.toFixed(2)}, ${(pose.yaw * 180 / Math.PI).toFixed(0)}°`
      : '--';
  }
}

function drawAxes() {
  const W = cv.width, H = cv.height;
  const [ox, oy] = w2s(0, 0);
  ctx.strokeStyle = 'rgba(239, 68, 68, 0.35)';
  ctx.lineWidth = 1.5;
  ctx.beginPath(); ctx.moveTo(0, oy); ctx.lineTo(W, oy); ctx.stroke();

  ctx.strokeStyle = 'rgba(16, 185, 129, 0.35)';
  ctx.beginPath(); ctx.moveTo(ox, 0); ctx.lineTo(ox, H); ctx.stroke();

  if (view.ppm > 22) {
    const [wx0, wy1] = s2w(0, 0), [wx1, wy0] = s2w(W, H);
    ctx.font = '11px ui-monospace, monospace';
    ctx.lineWidth = 1;
    ctx.fillStyle = 'rgba(248, 113, 113, 0.72)';
    for (let x = Math.ceil(wx0); x <= Math.floor(wx1); x++) {
      if (x === 0) continue;
      const [sx] = w2s(x, 0);
      ctx.strokeStyle = 'rgba(239, 68, 68, 0.35)';
      ctx.beginPath(); ctx.moveTo(sx, oy - 3); ctx.lineTo(sx, oy + 3); ctx.stroke();
      ctx.fillText(String(x), sx + 2, oy + 13);
    }
    ctx.fillStyle = 'rgba(52, 211, 153, 0.72)';
    for (let y = Math.ceil(wy0); y <= Math.floor(wy1); y++) {
      if (y === 0) continue;
      const [, sy] = w2s(0, y);
      ctx.strokeStyle = 'rgba(16, 185, 129, 0.35)';
      ctx.beginPath(); ctx.moveTo(ox - 3, sy); ctx.lineTo(ox + 3, sy); ctx.stroke();
      ctx.fillText(String(y), ox + 6, sy - 3);
    }
  }

  ctx.font = 'bold 12px system-ui, sans-serif';
  ctx.fillStyle = 'rgba(248, 113, 113, 0.85)'; ctx.fillText('X', W - 20, oy - 8);
  ctx.fillStyle = 'rgba(52, 211, 153, 0.85)'; ctx.fillText('Y', ox + 8, 22);

  ctx.fillStyle = '#e2e8f0';
  ctx.beginPath(); ctx.arc(ox, oy, 4, 0, Math.PI * 2); ctx.fill();
  ctx.strokeStyle = '#0b0f17'; ctx.lineWidth = 1.5; ctx.stroke();
  ctx.font = 'bold 11px ui-monospace, monospace';
  ctx.strokeStyle = 'rgba(11, 15, 23, 0.9)'; ctx.lineWidth = 3;
  ctx.strokeText('O(0,0)', ox + 8, oy - 8);
  ctx.fillStyle = '#cbd5e1';
  ctx.fillText('O(0,0)', ox + 8, oy - 8);
}

function drawArrow(sx, sy, yaw, color, L) {
  L = L || 24;
  const ex = sx + Math.cos(-yaw) * L, ey = sy + Math.sin(-yaw) * L;
  ctx.strokeStyle = color;
  ctx.lineWidth = 2.5;
  ctx.beginPath(); ctx.moveTo(sx, sy); ctx.lineTo(ex, ey); ctx.stroke();
  const a = Math.atan2(ey - sy, ex - sx);
  ctx.beginPath();
  ctx.moveTo(ex, ey);
  ctx.lineTo(ex - 8 * Math.cos(a - 0.45), ey - 8 * Math.sin(a - 0.45));
  ctx.lineTo(ex - 8 * Math.cos(a + 0.45), ey - 8 * Math.sin(a + 0.45));
  ctx.closePath();
  ctx.fillStyle = color;
  ctx.fill();
}

function drawRobot(p) {
  const [sx, sy] = w2s(p.x, p.y);
  const ppm = view.ppm;
  const L = Math.max(26, 0.62 * ppm), Wd = Math.max(14, 0.32 * ppm);
  ctx.save();
  ctx.translate(sx, sy);
  ctx.rotate(-p.yaw);
  ctx.shadowColor = 'rgba(16, 185, 129, 0.65)';
  ctx.shadowBlur = 14;
  // legs
  ctx.strokeStyle = '#059669';
  ctx.lineWidth = Math.max(2, 0.05 * ppm);
  ctx.lineCap = 'round';
  for (const [fx, fy] of [[0.28, 0.38], [0.28, -0.38], [-0.28, 0.38], [-0.28, -0.38]]) {
    ctx.beginPath();
    ctx.moveTo(fx * L * 0.9, fy * Wd);
    ctx.lineTo(fx * L * 0.9, fy * Wd * 1.5);
    ctx.stroke();
  }
  // body
  ctx.fillStyle = '#10b981';
  ctx.strokeStyle = '#ecfdf5';
  ctx.lineWidth = 1.6;
  roundRect(-L / 2, -Wd / 2, L, Wd, Math.max(4, Wd * 0.25));
  ctx.fill();
  ctx.stroke();
  // sensor head
  ctx.beginPath();
  ctx.arc(L / 2 + Wd * 0.12, 0, Wd * 0.28, 0, Math.PI * 2);
  ctx.fillStyle = '#34d399';
  ctx.fill();
  ctx.stroke();
  ctx.restore();
  // heading indicator
  drawArrow(sx, sy, p.yaw, '#6ee7b7', Math.max(18, 0.32 * ppm));
}

// map interactions
let mode = null, down = null;

function goalScreen() { return goal ? w2s(goal.x, goal.y) : null; }

cv.addEventListener('contextmenu', e => e.preventDefault());
cv.addEventListener('mousedown', e => {
  e.preventDefault();
  down = { x: e.clientX, y: e.clientY, cx0: view.cx, cy0: view.cy, moved: false };
  if (e.button === 1) { mode = 'pan'; return; }
  if (e.button !== 0) { mode = null; return; }
  const gs = goalScreen();
  mode = (gs && Math.hypot(e.offsetX - gs[0], e.offsetY - gs[1]) < 20) ? 'goal-move' : 'click';
});

cv.addEventListener('mousemove', e => {
  if (!down) return;
  const dx = e.clientX - down.x, dy = e.clientY - down.y;
  if (Math.abs(dx) + Math.abs(dy) > 4) down.moved = true;
  if (mode === 'pan' && down.moved) {
    if (followMode) {
      followMode = false;
      document.getElementById('btnFollow').classList.remove('active');
    }
    view.cx = down.cx0 - dx / view.ppm;
    view.cy = down.cy0 + dy / view.ppm;
    userAdjusted = true;
    draw();
  } else if (mode === 'goal-move' && down.moved) {
    const [wx, wy] = s2w(e.offsetX, e.offsetY);
    goal.x = wx;
    goal.y = wy;
    draw();
  }
});

cv.addEventListener('mouseup', e => {
  if (!down) { mode = null; return; }
  const moved = down.moved;
  if (mode === 'click' && !moved) {
    const [wx, wy] = s2w(e.offsetX, e.offsetY);
    if (recordMode) {
      const name = prompt('给这个点起个名字：', '点' + (points.length + 1));
      if (name && name.trim()) {
        const yv = prompt('朝向（0–360°，可留空）：', '');
        let yaw = null;
        if (yv && yv.trim() !== '' && isFinite(parseFloat(yv))) {
          yaw = Math.max(0, Math.min(360, parseFloat(yv)));
        }
        wsSend({ type: 'save_point', name: name.trim(), x: wx, y: wy, yaw: yaw });
      }
      recordMode = false;
      document.getElementById('btnRecord').classList.remove('active');
      cv.style.cursor = 'crosshair';
      draw();
    } else {
      goal = { x: wx, y: wy, yaw: null };
      syncYawUI(null);
      sendGoal();
    }
  } else if (mode === 'goal-move' && moved) {
    sendGoal();
  }
  down = null;
  mode = null;
  draw();
});

cv.addEventListener('wheel', e => {
  e.preventDefault();
  userAdjusted = true;
  const [wx, wy] = s2w(e.offsetX, e.offsetY);
  view.ppm = Math.max(5, Math.min(2000, view.ppm * (e.deltaY < 0 ? 1.15 : 1 / 1.15)));
  const [nx, ny] = s2w(e.offsetX, e.offsetY);
  view.cx += wx - nx;
  view.cy += wy - ny;
  draw();
}, { passive: false });

// toolbar & buttons
document.getElementById('btnZoomIn').onclick = () => zoomBy(1.25);
document.getElementById('btnZoomOut').onclick = () => zoomBy(1 / 1.25);
document.getElementById('btnFit').onclick = () => {
  followMode = false;
  document.getElementById('btnFollow').classList.remove('active');
  userAdjusted = false;
  fitView();
  draw();
};
document.getElementById('btnFollow').onclick = () => {
  followMode = !followMode;
  document.getElementById('btnFollow').classList.toggle('active', followMode);
  draw();
};

document.getElementById('btnStart').onclick = () => wsSend({ type: 'start' });
document.getElementById('btnStop').onclick = () => wsSend({ type: 'stop' });
document.getElementById('btnEstop').onclick = () => wsSend({ type: 'stop' });
document.getElementById('btnResume').onclick = () => wsSend({ type: 'resume' });
document.getElementById('btnRecord').onclick = () => {
  recordMode = !recordMode;
  document.getElementById('btnRecord').classList.toggle('active', recordMode);
  cv.style.cursor = recordMode ? 'copy' : 'crosshair';
};
const btnRecordPose = document.getElementById('btnRecordPose');
if (btnRecordPose) {
  btnRecordPose.onclick = () => {
    if (!pose || !isFinite(pose.x) || !isFinite(pose.y)) {
      alert('当前尚未获取到有效定位位姿，请先等待定位收敛');
      return;
    }
    const px = Number(pose.x.toFixed(3));
    const py = Number(pose.y.toFixed(3));
    let curDeg = Math.round(((pose.yaw * 180 / Math.PI) % 360 + 360) % 360);
    if (curDeg === 360) curDeg = 0;
    const name = prompt(`记录当前位姿 (${px.toFixed(2)}, ${py.toFixed(2)}, ${curDeg}°) 为标记点，起个名字：`, '点' + (points.length + 1));
    if (!name || !name.trim()) return;
    const yv = prompt('朝向（0–360°，默认当前朝向，清空则不约束）：', String(curDeg));
    if (yv === null) return;
    let yaw = null;
    if (yv.trim() !== '' && isFinite(parseFloat(yv))) {
      yaw = ((parseFloat(yv) % 360) + 360) % 360;
    }
    wsSend({ type: 'save_point', name: name.trim(), x: px, y: py, yaw: yaw });
  };
}
document.getElementById('btnReloc').onclick = () => wsSend({ type: 'relocalize' });
document.getElementById('btnPrecision').onclick = () => {
  wsSend({ type: 'precision_mode', enabled: !precisionMode });
};
document.getElementById('btnClear').onclick = () => {
  goal = null; path = []; trail = [];
  wsSend({ type: 'clear' });
  document.getElementById('goal').textContent = '--';
  document.getElementById('dist').textContent = '--';
  syncYawUI(null);
  draw();
};

const btnSwitchFloorEl = document.getElementById('btnSwitchFloor');
if (btnSwitchFloorEl) {
  btnSwitchFloorEl.onclick = () => {
    const sel = document.getElementById('floorSelect');
    const chk = document.getElementById('chkUsePrior');
    const fid = sel ? sel.value : '';
    if (!fid) return;
    const usePrior = chk ? !!chk.checked : true;
    wsSend({ type: 'set_floor', floor_id: fid, use_prior: usePrior });
  };
}

function sendGoal() {
  if (!goal) return;
  const msg = { type: 'goal', x: goal.x, y: goal.y };
  if (goal.yaw != null) msg.yaw = goal.yaw;
  wsSend(msg);
}

const yawInput = document.getElementById('yawdeg');
const yawChips = document.querySelectorAll('#yawChips .yaw-chip');

function syncYawUI(yawRad) {
  const deg = yawRad == null ? '' : (((yawRad * 180 / Math.PI) % 360 + 360) % 360).toFixed(0);
  if (document.activeElement !== yawInput) yawInput.value = deg;
  document.getElementById('yawv').textContent = deg === '' ? '不约束' : deg + '°';
  yawChips.forEach(ch => {
    ch.classList.toggle('active', ch.dataset.yaw === deg);
  });
}

yawInput.oninput = () => {
  const v = yawInput.value.trim();
  if (!goal) {
    document.getElementById('yawv').textContent = v === '' ? '不约束' : Math.max(0, Math.min(360, Number(v))).toFixed(0) + '°';
    return;
  }
  if (v === '') {
    goal.yaw = null;
    syncYawUI(null);
  } else {
    const d = Math.max(0, Math.min(360, Number(v)));
    goal.yaw = d * Math.PI / 180;
    syncYawUI(goal.yaw);
  }
  sendGoal();
  draw();
};

yawChips.forEach(ch => {
  ch.onclick = () => {
    const val = ch.dataset.yaw;
    if (!goal) return;
    if (val === '') {
      goal.yaw = null;
      yawInput.value = '';
      syncYawUI(null);
    } else {
      const d = Number(val);
      goal.yaw = d * Math.PI / 180;
      yawInput.value = String(d);
      syncYawUI(goal.yaw);
    }
    sendGoal();
    draw();
  };
});

const speedEl = document.getElementById('speed');
speedEl.oninput = () => {
  document.getElementById('speedv').textContent = Number(speedEl.value).toFixed(2);
  wsSend({ type: 'speed', value: Number(speedEl.value) });
};

let ws = null;
function connect() {
  ws = new WebSocket(`ws://${location.host}/ws`);
  ws.onopen = () => { setConn('已连接', true); };
  ws.onclose = () => { setConn('断开', false); setTimeout(connect, 1500); };
  ws.onmessage = ev => {
    const d = JSON.parse(ev.data);
    const nextFloorVer = (d.floor_version != null) ? Number(d.floor_version) : 1;
    let floorSwitched = false;
    if (floorVersion === null) {
      floorVersion = nextFloorVer;
    } else if (d.floor_version && nextFloorVer !== floorVersion) {
      floorVersion = nextFloorVer;
      floorSwitched = true;
      goal = null;
      path = [];
      trail = [];
      userAdjusted = false;
      document.getElementById('goal').textContent = '--';
      document.getElementById('dist').textContent = '--';
      syncYawUI(null);
      loadFloorMap(d.floor_version);
    }

    pose = d.pose;
    path = floorSwitched ? [] : (d.path || []);
    status = d.status;
    dist = d.dist;
    points = d.points || [];
    renderPoints();
    renderFloorUI(d);

    // 本地目标优先，避免旧的 WS 状态把刚设的朝向覆盖掉
    if (!floorSwitched && d.goal) {
      if (!goal) goal = d.goal;
      else if (Math.hypot(goal.x - d.goal.x, goal.y - d.goal.y) > 0.02) goal = d.goal;
      else if (goal.yaw == null && d.goal.yaw != null) goal.yaw = d.goal.yaw;
    }

    speed = d.speed;
    cloud = d.cloud || [];
    if (pose) {
      const last = trail[trail.length - 1];
      if (!last || Math.hypot(pose.x - last[0], pose.y - last[1]) > 0.05) {
        trail.push([pose.x, pose.y]);
        if (trail.length > 3000) trail.shift();
      }
    }

    const sm = STATUS_META[status] || { label: status || '--', color: '#94a3b8' };
    const statusEl = document.getElementById('status');
    statusEl.textContent = sm.label;
    statusEl.style.color = sm.color;

    precisionMode = !!d.precision_mode;
    const btnPrec = document.getElementById('btnPrecision');
    btnPrec.classList.toggle('active', precisionMode);
    btnPrec.setAttribute('aria-pressed', precisionMode ? 'true' : 'false');
    document.getElementById('precSub').textContent = precisionMode
      ? '已开启 · 3-DOF 精调 ≤10cm / 2°'
      : '关闭 · 标准 ≤25cm';
    document.getElementById('precTop').style.display = precisionMode ? 'inline-flex' : 'none';

    const btnReloc = document.getElementById('btnReloc');
    const relocActive = status === 'RELOCALIZING' || !!d.relocalizing;
    btnReloc.classList.toggle('busy', relocActive);
    document.getElementById('relocBtnTxt').textContent = relocActive ? '重定位中...' : '自动重定位';

    document.getElementById('relocmsg').textContent = d.reloc_msg || '--';
    document.getElementById('dist').textContent = dist == null ? '--' : dist.toFixed(2) + ' m';
    document.getElementById('spd').textContent = speed.toFixed(2) + ' m/s';

    if (goal) {
      syncYawUI(goal.yaw);
    }
    document.getElementById('goal').textContent = goal
      ? (goal.yaw == null
          ? `${goal.x.toFixed(2)}, ${goal.y.toFixed(2)}`
          : `${goal.x.toFixed(2)}, ${goal.y.toFixed(2)}, ${(goal.yaw * 180 / Math.PI).toFixed(0)}°`)
      : '--';

    if (document.activeElement !== speedEl) {
      speedEl.value = speed;
      document.getElementById('speedv').textContent = Number(speed).toFixed(2);
    }
    draw();
  };
}

function renderFloorUI(d) {
  const fsmEnabled = !!d.fsm_enabled;
  const floorId = d.floor_id || '';
  const floorsArr = Array.isArray(d.floors) ? d.floors : [];

  const floorTopEl = document.getElementById('floorTop');
  if (floorTopEl) {
    if (fsmEnabled && floorId) {
      floorTopEl.textContent = floorId;
      floorTopEl.className = d.in_transit ? 'badge st-warn' : 'badge st-ready';
    } else if (floorId) {
      floorTopEl.textContent = floorId + ' (单层)';
      floorTopEl.className = 'badge st-idle';
    } else {
      floorTopEl.textContent = '单层';
      floorTopEl.className = 'badge st-idle';
    }
  }

  const fsmBadge = document.getElementById('fsmEnabledBadge');
  if (fsmBadge) {
    fsmBadge.textContent = fsmEnabled ? '已启用' : '未启用（单层模式）';
    fsmBadge.className = 'badge ' + (fsmEnabled ? 'st-ok' : 'st-idle');
  }

  const floorIdEl = document.getElementById('floorId');
  if (floorIdEl) floorIdEl.textContent = floorId || (fsmEnabled ? '--' : '单层');

  const FSM_STATE_LABELS = {
    S0_NORMAL_NAV: 'S0 正常导航',
    S1_APPROACHING_ELEVATOR: 'S1 接近电梯口',
    S2_ENTERING_CABIN: 'S2 进入轿厢',
    S3_IN_ELEVATOR_TRANSIT: 'S3 乘梯隔离中',
    S4_DOOR_OPEN_RELOCALIZING: 'S4 开门裁决中',
    S5_AUTO_EXITING: 'S5 自主避障出梯中',
    S5_STATIONARY_RELOC: 'S5 厅内静止重定位中',
    S5_EXITING_AND_VERIFY: 'S5 出梯定位验证中',
    S_RECOVERY: '安全恢复态',
  };
  const fsmStateEl = document.getElementById('fsmState');
  if (fsmStateEl) fsmStateEl.textContent = FSM_STATE_LABELS[d.fsm_state] || d.fsm_state || '--';

  const fsmDzEl = document.getElementById('fsmDz');
  if (fsmDzEl) {
    if (d.last_dz_m === null || d.last_dz_m === undefined) {
      fsmDzEl.textContent = '--';
    } else {
      const dz = Number(d.last_dz_m);
      fsmDzEl.textContent = (dz >= 0 ? '+' : '') + dz.toFixed(2) + ' m';
    }
  }

  const fsmMsgEl = document.getElementById('fsmMsg');
  if (fsmMsgEl) {
    fsmMsgEl.textContent = d.fsm_msg || (fsmEnabled ? '就绪' : '多楼层状态机未启用（floors_registry.yaml enabled: false）');
  }

  const floorSel = document.getElementById('floorSelect');
  const nextFloorSig = JSON.stringify(floorsArr);
  if (floorSel && nextFloorSig !== floorSig) {
    const prevVal = floorSel.value;
    floorSig = nextFloorSig;
    floorSel.innerHTML = '';
    if (!floorsArr.length) {
      const opt = document.createElement('option');
      opt.value = '';
      opt.textContent = '-- 无楼层 --';
      floorSel.appendChild(opt);
    } else {
      for (const fid of floorsArr) {
        const opt = document.createElement('option');
        opt.value = fid;
        opt.textContent = fid;
        floorSel.appendChild(opt);
      }
      if (prevVal && floorsArr.includes(prevVal)) {
        floorSel.value = prevVal;
      } else if (floorId && floorsArr.includes(floorId)) {
        floorSel.value = floorId;
      }
    }
  }

  const btnSwitchFloor = document.getElementById('btnSwitchFloor');
  const chkUsePrior = document.getElementById('chkUsePrior');
  const fsmHint = document.getElementById('fsmDisabledHint');
  if (floorSel) floorSel.disabled = !fsmEnabled || !floorsArr.length;
  if (chkUsePrior) chkUsePrior.disabled = !fsmEnabled;
  if (btnSwitchFloor) btnSwitchFloor.disabled = !fsmEnabled || !floorsArr.length;
  if (fsmHint) fsmHint.style.display = fsmEnabled ? 'none' : 'block';
}

let editingName = null;

function coordText(p) {
  let t = `x=${p.x.toFixed(2)}  y=${p.y.toFixed(2)}`;
  if (p.yaw !== null && p.yaw !== undefined) t += `  ${Math.round(p.yaw)}°`;
  return t;
}

function setGoalFromPoint(p) {
  goal = {
    x: p.x,
    y: p.y,
    yaw: (p.yaw === null || p.yaw === undefined) ? null : p.yaw * Math.PI / 180
  };
  yawInput.value = goal.yaw === null ? '' : String(Math.round(p.yaw));
  syncYawUI(goal.yaw);
  sendGoal();
  draw();
}

function renderPoints() {
  const sig = JSON.stringify(points) + '|' + editingName;
  if (sig === pointSig) return;
  pointSig = sig;
  document.getElementById('pointCount').textContent = String(points.length);
  const box = document.getElementById('pointList');
  box.innerHTML = '';
  if (!points.length) {
    box.innerHTML = '<div style="color:#64748b;font-size:12px;padding:6px 2px">暂无标记点，点击右上角「+ 当前位姿」或「+ 地图标记」添加</div>';
    return;
  }
  for (const p of points) {
    const row = document.createElement('div');
    row.className = 'pitem';
    if (editingName === p.name) {
      const edit = document.createElement('div');
      edit.className = 'pedit';
      const nameIn = document.createElement('input');
      nameIn.value = p.name;
      nameIn.placeholder = '名称';
      const xy = document.createElement('div');
      xy.className = 'prow';
      const xIn = document.createElement('input');
      xIn.type = 'number'; xIn.step = '0.01'; xIn.value = p.x.toFixed(2);
      const yIn = document.createElement('input');
      yIn.type = 'number'; yIn.step = '0.01'; yIn.value = p.y.toFixed(2);
      xy.appendChild(xIn); xy.appendChild(yIn);
      const yawIn = document.createElement('input');
      yawIn.type = 'number'; yawIn.min = '0'; yawIn.max = '360'; yawIn.step = '1';
      yawIn.placeholder = '朝向 0–360°，留空不约束';
      if (p.yaw !== null && p.yaw !== undefined) yawIn.value = String(Math.round(p.yaw));
      const btns = document.createElement('div');
      btns.className = 'prow';
      const save = document.createElement('button'); save.textContent = '保存'; save.className = 'pgo';
      const cancel = document.createElement('button'); cancel.textContent = '取消';
      save.onclick = () => {
        const newName = nameIn.value.trim();
        if (!newName) { alert('名字不能为空'); return; }
        const nx = parseFloat(xIn.value), ny = parseFloat(yIn.value);
        if (!isFinite(nx) || !isFinite(ny)) { alert('坐标无效'); return; }
        const yv = yawIn.value.trim();
        const yaw = yv === '' ? null : Math.max(0, Math.min(360, parseFloat(yv)));
        wsSend({ type: 'save_point', name: newName, x: nx, y: ny, yaw: yaw });
        if (newName !== p.name) wsSend({ type: 'delete_point', name: p.name });
        editingName = null;
        setTimeout(renderPoints, 50);
      };
      cancel.onclick = () => { editingName = null; renderPoints(); };
      btns.appendChild(save); btns.appendChild(cancel);
      edit.appendChild(nameIn); edit.appendChild(xy); edit.appendChild(yawIn); edit.appendChild(btns);
      row.appendChild(edit);
    } else {
      const info = document.createElement('div');
      info.className = 'pinfo';
      const name = document.createElement('span');
      name.className = 'pname'; name.textContent = p.name;
      const coord = document.createElement('span');
      coord.className = 'pcoord'; coord.textContent = coordText(p);
      info.appendChild(name); info.appendChild(coord);

      const go = document.createElement('button');
      go.textContent = '去'; go.className = 'pgo';
      go.onclick = () => setGoalFromPoint(p);

      const edit = document.createElement('button');
      edit.textContent = '编辑';
      edit.onclick = () => { editingName = p.name; renderPoints(); };

      const del = document.createElement('button');
      del.textContent = '删除'; del.className = 'pdel';
      del.onclick = () => wsSend({ type: 'delete_point', name: p.name });

      row.appendChild(info); row.appendChild(go); row.appendChild(edit); row.appendChild(del);
    }
    box.appendChild(row);
  }
}

function setConn(txt, ok) {
  const wsEl = document.getElementById('ws');
  wsEl.textContent = txt;
  wsEl.style.color = ok ? '#34d399' : '#f87171';
  wsEl.style.borderColor = ok ? 'rgba(16, 185, 129, 0.4)' : 'rgba(239, 68, 68, 0.4)';
  wsEl.style.background = ok ? 'rgba(16, 185, 129, 0.12)' : 'rgba(239, 68, 68, 0.12)';

  document.getElementById('connTop').textContent = txt;
  const dot = document.getElementById('dot');
  dot.className = 'dot ' + (ok ? 'live' : 'dead');
}

function wsSend(o) {
  if (ws && ws.readyState === 1) ws.send(JSON.stringify(o));
}

window.addEventListener('load', () => { resize(); if (!userAdjusted) fitView(); draw(); });
resize();
connect();
