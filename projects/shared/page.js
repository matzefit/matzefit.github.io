// Theme (shared with the homepage), tooltip and small helpers.
(function () {
  try { if (localStorage.getItem('theme') === 'light') document.body.classList.add('light'); } catch (e) {}
  var b = document.getElementById('theme-toggle');
  function label() { b.textContent = document.body.classList.contains('light') ? 'Dark' : 'Light'; }
  label();
  b.addEventListener('click', function () {
    var light = document.body.classList.toggle('light');
    try { localStorage.setItem('theme', light ? 'light' : 'dark'); } catch (e) {}
    label();
    window.dispatchEvent(new Event('themechange'));
  });
  window.cssVar = function (n) { return getComputedStyle(document.body).getPropertyValue(n).trim(); };
  window.unpack = function (s, T) {
    var raw = atob(s), a = new Uint8Array(raw.length);
    for (var i = 0; i < raw.length; i++) a[i] = raw.charCodeAt(i);
    return new (T || Uint8Array)(a.buffer);
  };
  var tip = document.createElement('div');
  tip.className = 'tip';
  document.body.appendChild(tip);
  window.showTip = function (e, html) {
    if (!html) { tip.style.opacity = 0; return; }
    tip.innerHTML = html;
    var w = tip.offsetWidth, h = tip.offsetHeight, x = e.clientX + 14, y = e.clientY + 14;
    if (x + w > innerWidth - 8) x = Math.max(8, e.clientX - w - 14);
    if (y + h > innerHeight - 8) y = e.clientY - h - 14;
    tip.style.left = x + 'px'; tip.style.top = y + 'px'; tip.style.opacity = 1;
  };
  window.press = function (group, el) {
    group.querySelectorAll('button').forEach(function (n) { n.setAttribute('aria-pressed', n === el); });
  };
  window.mixer = function (stops) { // hex stops -> function(t) -> [r, g, b]
    var c = stops.map(function (h) { return [1, 3, 5].map(function (i) { return parseInt(h.substr(i, 2), 16); }); });
    return function (t) {
      t = Math.max(0, Math.min(1, t)) * (c.length - 1);
      var i = Math.min(c.length - 2, Math.floor(t)), f = t - i;
      return [0, 1, 2].map(function (j) { return Math.round(c[i][j] + (c[i + 1][j] - c[i][j]) * f); });
    };
  };
})();
