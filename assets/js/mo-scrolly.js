/* ==========================================================================
   Model Optimization — The Big Picture: the scroll-driven stage.
   <div class="scrolly"> holds a sticky .sc-stage and a column of
   <section class="sc-step" data-scene="ID"> cards. As a card reaches the
   reading line, the stage draws scene ID from mo-bigpic.js (window.MOBP).
   ========================================================================== */
(function () {
  'use strict';
  var root = document.querySelector('.scrolly');
  var BP = window.MOBP;
  if (!root || !BP) return;
  var esc = BP.esc, ACTS = BP.ACTS, ROMAN = ['I', 'II', 'III', 'IV', 'V'];

  var stage = root.querySelector('.sc-stage'), view = root.querySelector('.sc-view');
  var titleEl = root.querySelector('.sc-title'), actEl = root.querySelector('.sc-act'), scaleEl = root.querySelector('.sc-scale'), numEl = root.querySelector('.sc-num');
  var strip = root.querySelector('.sc-strip'), legend = root.querySelector('.sc-legend');
  var steps = Array.prototype.slice.call(root.querySelectorAll('.sc-step')).filter(function (st) { return BP.byId[st.getAttribute('data-scene')]; });
  // the scenes, in the order the page tells them
  var S = steps.map(function (st) { return BP.byId[st.getAttribute('data-scene')]; });
  var cur = -1, layer = null;

  if (strip) {
    S.forEach(function (sc, i) {
      if (i && S[i - 1].act !== sc.act) { var gp = document.createElement('span'); gp.className = 'gap'; strip.appendChild(gp); }
      var b = document.createElement('button');
      b.type = 'button'; b.title = (i + 1) + ' · ' + sc.title; b.setAttribute('aria-label', 'Scene ' + (i + 1) + ': ' + sc.title);
      b.addEventListener('click', function () { steps[i].scrollIntoView({ behavior: 'smooth', block: 'center' }); });
      strip.appendChild(b);
    });
  }
  if (legend) legend.innerHTML = ACTS.map(function (a, i) { return '<span data-a="' + i + '">' + esc(a) + '</span>'; }).join('');

  function show(i) {
    if (i === cur || !S[i]) return;
    var sc = S[i], back = i < cur, old = layer;
    layer = document.createElement('div');
    layer.className = 'sc-layer ' + (back ? 'zout' : 'zin');
    layer.innerHTML = '<svg class="sc-svg" viewBox="0 0 640 420" role="img" aria-label="' + esc(sc.title) + '">' + sc.draw() + '</svg>';
    view.appendChild(layer);
    void layer.offsetWidth;
    layer.classList.remove('zin', 'zout');
    if (old) {
      old.classList.add(back ? 'gone-out' : 'gone-in');
      setTimeout(function () { if (old.parentNode) old.parentNode.removeChild(old); }, 800);
    }
    cur = i;
    if (titleEl) titleEl.textContent = sc.title;
    if (actEl) actEl.textContent = 'Act ' + ROMAN[sc.act] + ' · ' + ACTS[sc.act];
    if (scaleEl) scaleEl.textContent = sc.scale;
    if (numEl) numEl.textContent = 'scene ' + (i + 1) + ' / ' + S.length;
    if (strip) Array.prototype.forEach.call(strip.querySelectorAll('button'), function (b, k) { b.classList.toggle('on', k === i); b.classList.toggle('past', k < i); });
    if (legend) Array.prototype.forEach.call(legend.children, function (sp) { sp.classList.toggle('on', +sp.getAttribute('data-a') === sc.act); });
    steps.forEach(function (st, k) { st.classList.toggle('on', k === i); });
  }

  // the reading line: the middle of the window on wide screens, below the sticky stage on phones
  var ticking = false;
  function pick() {
    ticking = false;
    var narrow = window.innerWidth <= 900, line = window.innerHeight * (narrow ? .72 : .5), best = -1, bd = Infinity;
    steps.forEach(function (st, k) {
      var card = st.querySelector('.sc-card'), r = (card || st).getBoundingClientRect();
      var d = r.top <= line && r.bottom >= line ? 0 : Math.min(Math.abs(r.top - line), Math.abs(r.bottom - line));
      if (d < bd) { bd = d; best = k; }
    });
    if (best >= 0) show(best);
  }
  window.addEventListener('scroll', function () { if (!ticking) { ticking = true; requestAnimationFrame(pick); } }, { passive: true });
  window.addEventListener('resize', pick);
  stage.classList.add('ready');
  var ns = root.querySelector('.sc-noscript'); if (ns) ns.parentNode.removeChild(ns);
  pick(); if (cur < 0) show(0);
  window.MOScrolly = { scenes: S.length, show: show };
})();
