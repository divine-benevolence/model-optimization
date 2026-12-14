/* ==========================================================================
   Sepia warmth — a Night Shift–style colour-temperature slider.
   Shared by every site in the knowledge base that has a Sepia theme.

   Markup (inside the appearance panel, right after the Theme row):
     <div class="pf-row" data-warmth="SITE-warmth" hidden><span class="pf-k">Warmth</span></div>
   The row is shown only while <html data-theme="sepia">.
   A page with no row of its own (one that follows another page's theme) can
   still honour the saved level: <script src="warmth.js" data-key="SITE-warmth" defer>.

   How it works. The sepia theme's own colours (the custom properties in the
   `[data-theme="sepia"]` rule) are read from the stylesheet. Only the warm
   neutrals are touched — paper, surfaces, ink, rules — never the accents or
   chart colours. Like Night Shift, the slider moves the page's white point:
   every neutral is multiplied, in linear light, by a per-channel gain and then
   rescaled to its original luminance, so text/paper contrast is kept (the warm
   end dims a little, as a phone does).
     0   Less Warm  — the paper keeps only a fifth of its tint (near-neutral)
     50  the theme exactly as designed (a detent; double-click to return)
     100 More Warm  — the paper becomes the 3000 K black-body white (amber)
   Gains are interpolated in log space, so equal steps look equal.

   No-flash: the computed colours are cached in localStorage under the row's
   key, and a one-liner in <head> applies them before first paint:
     try{var w=JSON.parse(localStorage.getItem('SITE-warmth')||'null'),d=document.documentElement;
       if(w&&w.v&&d.getAttribute('data-theme')==='sepia')for(var p in w.v)d.style.setProperty(p,w.v[p]);}catch(e){}
   ========================================================================== */
(function () {
  'use strict';
  var row = document.querySelector('[data-warmth]');
  var me = document.currentScript;
  var KEY = (row && row.getAttribute('data-warmth')) || (me && me.getAttribute('data-key')) || 'warmth';
  var html = document.documentElement;
  var DEFAULT = 50;

  // ---------------------------------------------------------------- colour
  function clamp(x, a, b) { return x < a ? a : x > b ? b : x; }
  function toLin(c) { c /= 255; return c <= 0.04045 ? c / 12.92 : Math.pow((c + 0.055) / 1.055, 2.4); }
  function toSrgb(c) { c = clamp(c, 0, 1); return Math.round(255 * (c <= 0.0031308 ? 12.92 * c : 1.055 * Math.pow(c, 1 / 2.4) - 0.055)); }
  function lum(l) { return 0.2126 * l[0] + 0.7152 * l[1] + 0.0722 * l[2]; }
  function parse(s) {
    s = String(s).trim();
    var m = /^#([0-9a-f]{3,8})$/i.exec(s);
    if (m) {
      var h = m[1];
      if (h.length === 3 || h.length === 4) h = h.replace(/./g, '$&$&');
      if (h.length !== 6 && h.length !== 8) return null;
      return { rgb: [0, 2, 4].map(function (i) { return parseInt(h.substr(i, 2), 16); }), a: h.length === 8 ? parseInt(h.substr(6, 2), 16) / 255 : null, hex: true };
    }
    m = /^rgba?\(\s*([\d.]+)[\s,]+([\d.]+)[\s,]+([\d.]+)\s*(?:[,/]\s*([\d.]+%?))?\s*\)$/i.exec(s);
    if (m) {
      var a = m[4] == null ? null : (/%$/.test(m[4]) ? parseFloat(m[4]) / 100 : parseFloat(m[4]));
      return { rgb: [+m[1], +m[2], +m[3]], a: a, hex: false };
    }
    return null;
  }
  function fmt(rgb, a, hex) {
    if (a == null && hex) return '#' + rgb.map(function (v) { return ('0' + v.toString(16)).slice(-2); }).join('').toUpperCase();
    return a == null ? 'rgb(' + rgb.join(', ') + ')' : 'rgba(' + rgb.join(', ') + ', ' + (+a.toFixed(3)) + ')';
  }
  // OKLab chroma — tells a warm neutral (paper, ink, rule) from an accent.
  function chroma(lin) {
    var l = Math.cbrt(0.4122214708 * lin[0] + 0.5363325363 * lin[1] + 0.0514459929 * lin[2]);
    var m = Math.cbrt(0.2119034982 * lin[0] + 0.6806995451 * lin[1] + 0.1073969566 * lin[2]);
    var s = Math.cbrt(0.0883024619 * lin[0] + 0.2817188376 * lin[1] + 0.6299787005 * lin[2]);
    var a = 1.9779984951 * l - 2.4285922050 * m + 0.4505937099 * s;
    var b = 0.0259040371 * l + 0.7827717662 * m - 0.8086757660 * s;
    return { C: Math.sqrt(a * a + b * b), h: Math.atan2(b, a) * 180 / Math.PI };
  }
  // Black-body white point (Tanner Helland's fit, sRGB 0–255), as linear light.
  function blackbody(T) {
    var t = T / 100, r, g, b;
    r = t <= 66 ? 255 : 329.698727446 * Math.pow(t - 60, -0.1332047592);
    g = t <= 66 ? 99.4708025861 * Math.log(t) - 161.1195681661 : 288.1221695283 * Math.pow(t - 60, -0.0755148492);
    b = t >= 66 ? 255 : t <= 19 ? 0 : 138.5177312231 * Math.log(t - 10) - 305.0447927307;
    return [clamp(r, 0, 255), clamp(g, 0, 255), clamp(b, 0, 255)];
  }
  function bbLin(T) { return blackbody(T).map(toLin); }

  // ------------------------------------------------- the theme's palette
  var SEL = /^\s*(:root|html)\s*\[\s*data-theme\s*=\s*["']?sepia["']?\s*\]\s*$/i;
  function sepiaTokens() {
    var out = {};
    function walk(rules) {
      for (var i = 0; i < rules.length; i++) {
        var r = rules[i];
        if (r.cssRules && !r.selectorText) { try { walk(r.cssRules); } catch (e) {} continue; }
        if (!r.selectorText || !r.style) continue;
        if (!r.selectorText.split(',').some(function (p) { return SEL.test(p); })) continue;
        for (var j = 0; j < r.style.length; j++) {
          var name = r.style[j];
          if (name.indexOf('--') !== 0) continue;
          var raw = r.style.getPropertyValue(name).trim(), c = parse(raw);
          if (!c) continue;
          var lin = c.rgb.map(toLin), ch = chroma(lin);
          // warm neutrals only: low chroma, or the paper-yellow family (hue 55–110°) at modest chroma
          if (ch.C > 0.105 || (ch.C > 0.045 && (ch.h < 50 || ch.h > 115))) continue;
          out[name] = { raw: raw, c: c, lin: lin };
        }
      }
    }
    for (var s = 0; s < document.styleSheets.length; s++) {
      try { walk(document.styleSheets[s].cssRules); } catch (e) { /* cross-origin sheet */ }
    }
    return out;
  }
  var TOK = sepiaTokens(), names = Object.keys(TOK);
  if (!names.length) { if (row) row.remove(); return; }

  // The page background (--bg, else the lightest opaque token) carries the theme's tint.
  var paper = ['--bg', '--paper', '--page', '--background'].filter(function (n) { return TOK[n] && TOK[n].c.a == null; })[0] ||
    names.filter(function (n) { return TOK[n].c.a == null; }).sort(function (a, b) { return lum(TOK[b].lin) - lum(TOK[a].lin); })[0] || names[0];
  // tint = paper / its own luminance (per channel, linear light); neutral white is [1,1,1]
  var pY = lum(TOK[paper].lin);
  var tint = TOK[paper].lin.map(function (x) { return Math.max(x, 1e-4) / pY; });
  // Night Shift's warm end: the black-body white at WARM_K, at the same luminance
  var WARM_K = 3000, COOL_KEEP = 0.2, WARM_DIM = 0.86;
  var bw = bbLin(WARM_K), bwY = lum(bw);
  var warm = bw.map(function (x) { return Math.max(x, 1e-4) / bwY; });

  // Per-channel gain for a slider level: log-interpolated, so equal steps look equal.
  //   0 … 50  : from the paper keeping COOL_KEEP of its tint (near-neutral) to the theme as designed
  //   50 … 100: from the theme as designed to the warm black-body white
  function gainAt(level) {
    if (level <= 50) { var s = 1 - (1 - COOL_KEEP) * (50 - level) / 50; return tint.map(function (t) { return Math.pow(t, s - 1); }); }
    var u = (level - 50) / 50;
    return tint.map(function (t, i) { return Math.pow(warm[i] / t, u); });
  }
  function compute(level) {
    if (level === DEFAULT) return null;
    var gain = gainAt(level);
    var dim = 1 - (1 - WARM_DIM) * Math.max(0, (level - 50) / 50);   // a phone dims a little as it warms
    var v = {};
    names.forEach(function (n) {
      var t = TOK[n], l = t.lin.map(function (x, i) { return x * gain[i]; });
      var y0 = lum(t.lin), y1 = lum(l);
      if (y1 > 0) { var k = y0 * dim / y1; l = l.map(function (x) { return x * k; }); }
      // out of gamut (very light colours at the warm end): spill the lost light into the other channels
      for (var it = 0; it < 3; it++) {
        var over = 0, free = 0;
        l = l.map(function (x) { if (x > 1) { over += x - 1; return 1; } return x; });
        if (over <= 0) break;
        l.forEach(function (x, i) { if (x < 1) free += [0.2126, 0.7152, 0.0722][i]; });
        var lost = y0 * dim - lum(l); if (free <= 0 || lost <= 0) break;
        l = l.map(function (x) { return x < 1 ? x + lost / free * 0.6 : x; });
      }
      v[n] = fmt(l.map(toSrgb), t.c.a, t.c.hex);
    });
    return v;
  }
  function paperAt(level) { var v = compute(level); return v ? v[paper] : TOK[paper].raw; }

  // --------------------------------------------------------------- state
  var state = {};
  try { state = JSON.parse(localStorage.getItem(KEY) || '{}') || {}; } catch (e) {}
  var level = typeof state.l === 'number' ? clamp(Math.round(state.l), 0, 100) : DEFAULT;
  // tokens the <head> one-liner may have set from the cache (written by a sibling page, maybe with more tokens)
  var stale = state.v ? Object.keys(state.v) : [];
  function save(v) {
    if (!row) return;   // headless pages only read
    // keep a sibling page's extra tokens when they were computed for this same level
    if (v && state.l === level && state.v) v = Object.assign({}, state.v, v);
    state = v ? { l: level, v: v } : { l: level };
    try { localStorage.setItem(KEY, JSON.stringify(state)); } catch (e) {}
  }
  function isSepia() { return html.getAttribute('data-theme') === 'sepia'; }
  var meta = document.querySelector('meta[name="theme-color"]');

  function apply() {
    // clear inline values first so we can see which tokens the cascade still owes to the sepia rule
    names.concat(stale).forEach(function (n) { html.style.removeProperty(n); });
    stale = [];
    if (row) row.hidden = !isSepia();
    if (!isSepia()) return;
    var v = compute(level);
    save(v);
    if (!v) return;
    var cs = getComputedStyle(html);
    names.forEach(function (n) {
      // a more specific rule (an accent, a code theme…) owns this token right now: leave it alone
      if (cs.getPropertyValue(n).trim().toLowerCase() !== TOK[n].raw.toLowerCase()) return;
      html.style.setProperty(n, v[n]);
    });
    if (meta && v[paper]) meta.setAttribute('content', v[paper]);
  }

  var sync = function () {};
  if (row) (function () {
    // ----------------------------------------------------------------- UI
    var css = document.createElement('style');
    var stops = [7000, 6000, 5000, 4200, 3600, 3100, 2700].map(function (T, i, a) {
      var c = blackbody(T).map(Math.round);
      return 'rgb(' + c.join(',') + ') ' + Math.round(100 * i / (a.length - 1)) + '%';
    }).join(', ');
    css.textContent =
      '.wm{flex:1;min-width:12rem;display:grid;grid-template-columns:auto 1fr auto;align-items:center;column-gap:.55rem;row-gap:.2rem}' +
      '.wm svg{width:15px;height:15px;color:var(--ink-3,var(--text-3,currentColor));flex:none}' +
      '.wm .wm-hot{color:#E8892E}' +
      '.wm-track{position:relative;height:28px;display:flex;align-items:center}' +
      '.wm-track::before{content:"";position:absolute;left:0;right:0;top:50%;height:8px;margin-top:-4px;border-radius:99px;background:linear-gradient(90deg,' + stops + ');box-shadow:inset 0 0 0 1px rgba(60,40,10,.16)}' +
      '.wm-track::after{content:"";position:absolute;left:50%;top:50%;width:2px;height:14px;margin:-7px 0 0 -1px;border-radius:2px;background:rgba(60,40,10,.28);pointer-events:none}' +
      '.wm input{position:relative;z-index:1;-webkit-appearance:none;appearance:none;width:100%;height:28px;margin:0;background:transparent;cursor:pointer}' +
      '.wm input:focus{outline:none}' +
      '.wm input::-webkit-slider-runnable-track{height:28px;background:transparent}' +
      '.wm input::-moz-range-track{height:28px;background:transparent}' +
      '.wm input::-webkit-slider-thumb{-webkit-appearance:none;width:24px;height:24px;margin-top:2px;border-radius:50%;background:#fff;border:0;box-shadow:0 0 0 .5px rgba(0,0,0,.08),0 2px 6px rgba(0,0,0,.24),0 1px 1px rgba(0,0,0,.12)}' +
      '.wm input::-moz-range-thumb{width:24px;height:24px;border-radius:50%;background:#fff;border:0;box-shadow:0 0 0 .5px rgba(0,0,0,.08),0 2px 6px rgba(0,0,0,.24),0 1px 1px rgba(0,0,0,.12)}' +
      '.wm input:focus-visible::-webkit-slider-thumb{box-shadow:0 0 0 3px var(--acc,var(--accent,#E8892E)),0 2px 6px rgba(0,0,0,.24)}' +
      '.wm input:focus-visible::-moz-range-thumb{box-shadow:0 0 0 3px var(--acc,var(--accent,#E8892E)),0 2px 6px rgba(0,0,0,.24)}' +
      '.wm-ends{grid-column:2;display:flex;justify-content:space-between;font-size:.7rem;line-height:1.2;color:var(--ink-3,var(--text-3,inherit));font-family:var(--f-ui,inherit)}' +
      '.wm-ends button{font:inherit;color:inherit;background:none;border:0;padding:0;cursor:pointer;text-decoration:underline;text-underline-offset:2px}' +
      '.wm-ends button[hidden]{display:none}[data-warmth][hidden]{display:none!important}';
    document.head.appendChild(css);

    var sun = '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" aria-hidden="true"><circle cx="12" cy="12" r="4"/><path d="M12 2.5v2M12 19.5v2M2.5 12h2M19.5 12h2M5.3 5.3l1.4 1.4M17.3 17.3l1.4 1.4M5.3 18.7l1.4-1.4M17.3 6.7l1.4-1.4"/></svg>';
    var sunHot = '<svg class="wm-hot" viewBox="0 0 24 24" fill="currentColor" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" aria-hidden="true"><circle cx="12" cy="12" r="4.6"/><path fill="none" d="M12 2.5v2M12 19.5v2M2.5 12h2M19.5 12h2M5.3 5.3l1.4 1.4M17.3 17.3l1.4 1.4M5.3 18.7l1.4-1.4M17.3 6.7l1.4-1.4"/></svg>';
    var wrap = document.createElement('div');
    wrap.className = 'wm';
    wrap.innerHTML = sun +
      '<div class="wm-track"><input type="range" min="0" max="100" step="1" aria-label="Sepia warmth" aria-describedby="wmHint"></div>' +
      sunHot +
      '<div class="wm-ends" id="wmHint"><span>Less Warm</span><button type="button" hidden>Default</button><span>More Warm</span></div>';
    row.appendChild(wrap);
    var input = wrap.querySelector('input'), reset = wrap.querySelector('button');

    sync = function () {
      input.value = level;
      input.setAttribute('aria-valuetext', level === DEFAULT ? 'Theme default' : level < DEFAULT ? 'Less warm, ' + (DEFAULT - level) * 2 + '%' : 'More warm, ' + (level - DEFAULT) * 2 + '%');
      reset.hidden = level === DEFAULT;
    };
    var raf = 0;
    input.addEventListener('input', function () {
      level = +input.value;
      if (Math.abs(level - DEFAULT) <= 2) level = DEFAULT;   // gentle detent at the theme's own colour
      sync();
      if (!raf) raf = requestAnimationFrame(function () { raf = 0; apply(); });
    });
    input.addEventListener('dblclick', function () { level = DEFAULT; sync(); apply(); });
    reset.addEventListener('click', function () { level = DEFAULT; sync(); apply(); input.focus(); });

  })();

  // follow theme / accent / code-theme changes made by the site's own preferences code
  new MutationObserver(function (list) {
    if (list.some(function (m) { return m.attributeName !== 'style'; })) apply();
  }).observe(html, { attributes: true });
  window.addEventListener('storage', function (e) {   // another tab moved the slider
    if (e.key !== KEY) return;
    try { var s = JSON.parse(e.newValue || '{}') || {}; if (typeof s.l === 'number' && s.l !== level) { level = s.l; sync(); apply(); } } catch (x) {}
  });

  sync();
  apply();
  window.SepiaWarmth = { get level() { return level; }, set: function (l) { level = clamp(Math.round(l), 0, 100); sync(); apply(); }, paper: paperAt, tokens: names };
})();
