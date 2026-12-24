// Small canvas map of New York. Coordinates are metres from a local origin, outlines come from nyc-areas.js.
window.NycMap = function (stage, opt) {
  var canvas = document.createElement('canvas'), ctx = canvas.getContext('2d');
  stage.appendChild(canvas);
  var z = document.createElement('div');
  z.className = 'zoom';
  z.innerHTML = '<button aria-label="Zoom in">+</button><button aria-label="Zoom out">&minus;</button>';
  stage.appendChild(z);
  var E = [-27300, -25000, 21000, 22800], cx = (E[0] + E[2]) / 2, cy = (E[1] + E[3]) / 2;
  var W, H, dpr, base, k = 1, ox = 0, oy = 0, queued = false;
  var paths = NYC.map(function (a) {
    var p = new Path2D();
    a.r.forEach(function (r) { r.forEach(function (q, i) { i ? p.lineTo(q[0], q[1]) : p.moveTo(q[0], q[1]); }); p.closePath(); });
    return p;
  });
  function measure() {
    dpr = Math.min(2, window.devicePixelRatio || 1); W = stage.clientWidth; H = stage.clientHeight;
    canvas.width = W * dpr; canvas.height = H * dpr;
    base = Math.min(W / (E[2] - E[0]), H / (E[3] - E[1]));
  }
  function size() { measure(); draw(); }
  function clamp() {
    var mx = W * (k - 1) / 2 + W * .2 * (k > 1), my = H * (k - 1) / 2 + H * .2 * (k > 1);
    ox = Math.max(-mx, Math.min(mx, ox)); oy = Math.max(-my, Math.min(my, oy));
    canvas.style.touchAction = k > 1 ? 'none' : 'pan-y';
  }
  var api = {
    scale: function () { return base * k; },
    screen: function (x, y) { return [(x - cx) * base * k + W / 2 + ox, -(y - cy) * base * k + H / 2 + oy]; },
    world: function (sx, sy) { return [(sx - W / 2 - ox) / (base * k) + cx, -(sy - H / 2 - oy) / (base * k) + cy]; },
    redraw: function () { if (!queued) { queued = true; requestAnimationFrame(function () { queued = false; draw(); }); } },
    areaAt: function (sx, sy) {
      var w = api.world(sx, sy);
      ctx.setTransform(1, 0, 0, 1, 0, 0);
      for (var i = 0; i < paths.length; i++) if (ctx.isPointInPath(paths[i], w[0], w[1])) return i;
      return -1;
    }
  };
  function draw() {
    if (!W) return;
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0); ctx.clearRect(0, 0, W, H);
    var s = base * k * dpr, land = cssVar('--land'), line = cssVar('--line');
    ctx.setTransform(s, 0, 0, -s, (W / 2 + ox) * dpr - cx * s, (H / 2 + oy) * dpr + cy * s);
    ctx.lineWidth = .8 / (base * k); ctx.lineJoin = 'round';
    paths.forEach(function (p, i) { ctx.fillStyle = opt.fill ? opt.fill(i) || land : land; ctx.fill(p); ctx.strokeStyle = line; ctx.stroke(p); });
    var h = opt.outline ? opt.outline() : -1;
    if (h >= 0) { ctx.strokeStyle = cssVar('--text'); ctx.lineWidth = 2 / (base * k); ctx.stroke(paths[h]); }
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    if (opt.draw) opt.draw(ctx, W, H, k);
  }
  function zoom(f, x, y) {
    if (x === undefined) { x = W / 2; y = H / 2; }
    var n = Math.max(1, Math.min(24, k * f)); f = n / k;
    ox = x - W / 2 - (x - W / 2 - ox) * f; oy = y - H / 2 - (y - H / 2 - oy) * f; k = n;
    if (k === 1) ox = oy = 0;
    clamp(); api.redraw();
  }
  z.children[0].onclick = function () { zoom(1.7); };
  z.children[1].onclick = function () { zoom(1 / 1.7); };
  var P = {}, moved = 0;
  canvas.addEventListener('pointerdown', function (e) { P[e.pointerId] = [e.offsetX, e.offsetY]; moved = 0; canvas.setPointerCapture(e.pointerId); });
  canvas.addEventListener('pointermove', function (e) {
    var ids = Object.keys(P), q = P[e.pointerId];
    if (!q) { if (opt.hover) opt.hover(e, e.offsetX, e.offsetY); return; }
    if (ids.length === 2) {
      var o = P[ids[0] === String(e.pointerId) ? ids[1] : ids[0]];
      var d0 = Math.hypot(q[0] - o[0], q[1] - o[1]), d1 = Math.hypot(e.offsetX - o[0], e.offsetY - o[1]);
      if (d0 > 10) zoom(d1 / d0, (o[0] + e.offsetX) / 2, (o[1] + e.offsetY) / 2);
    } else if (k > 1) { ox += e.offsetX - q[0]; oy += e.offsetY - q[1]; clamp(); api.redraw(); }
    moved += Math.abs(e.offsetX - q[0]) + Math.abs(e.offsetY - q[1]);
    P[e.pointerId] = [e.offsetX, e.offsetY];
    if (moved > 6 && opt.leave) opt.leave();
  });
  function up(e) { if (P[e.pointerId] && moved < 6 && opt.hover && e.type === 'pointerup') opt.hover(e, e.offsetX, e.offsetY); delete P[e.pointerId]; }
  canvas.addEventListener('pointerup', up);
  canvas.addEventListener('pointercancel', up);
  canvas.addEventListener('pointerleave', function (e) { if (e.pointerType === 'mouse' && opt.leave) opt.leave(); });
  canvas.addEventListener('dblclick', function (e) { zoom(2, e.offsetX, e.offsetY); });
  canvas.addEventListener('wheel', function (e) {
    if (!e.ctrlKey && !e.metaKey) return; // plain scrolling still scrolls the page
    e.preventDefault(); zoom(Math.exp(-e.deltaY * .01), e.offsetX, e.offsetY);
  }, { passive: false });
  new ResizeObserver(size).observe(stage);
  window.addEventListener('themechange', api.redraw);
  canvas.style.touchAction = 'pan-y';
  measure(); // sizes are needed before the first frame if a button is pressed early
  return api;
};
