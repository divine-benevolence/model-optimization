/* The footer bar: Star, Bookmark, Share and Cite buttons beside the feedback link, and a small visitor count.
   Bookmarks stay in this browser; every guide on divine-benevolence.github.io shares one list.
   Visitor numbers come from /assets/visitors.json on the home site. No cookies, nothing stored about anyone.
   This file is the same in every guide: change it everywhere at once. */
(function (W, D) {
  'use strict';
  var KEY = 'guide-bookmarks', me = D.currentScript, HASH = me && me.getAttribute('data-hash'), live = [], seen = null;
  var I = { star: 'M12 3.4l2.7 5.5 6 .9-4.35 4.2 1 6L12 17.2 6.65 20l1-6L3.3 9.8l6-.9z', flag: 'M6.5 3.5h11v17L12 16.2 6.5 20.5z', share: 'M12 15V3.5M7.5 7.5L12 3.5l4.500 4M5 12v8.500h14V12', cite: 'M9.500 6.500C6 7.500 4.500 10 4.500 13v4.500h5.500V12H7M19.500 6.500C16 7.500 14.500 10 14.500 13v4.500H20V12h-3', eye: 'M2.500 12S6 5.500 12 5.500 21.500 12 21.500 12 18 18.500 12 18.500 2.500 12 2.500 12zM12 9a3 3 0 1 0 0 6 3 3 0 0 0 0-6z' };

  /* ---- helpers ---- */
  function el(tag, at, kids) { var e = D.createElement(tag); for (var k in at) if (at[k] != null) e.setAttribute(k, at[k]); [].concat(kids || []).forEach(function (c) { e.appendChild(typeof c === 'string' ? D.createTextNode(c) : c); }); return e; }
  function icon(d) { var N = 'http://www.w3.org/2000/svg', s = D.createElementNS(N, 'svg'), p = D.createElementNS(N, 'path'); s.setAttribute('viewBox', '0 0 24 24'); s.setAttribute('aria-hidden', 'true'); s.style.cssText = 'display:inline-block;width:1.05em;height:1.05em;vertical-align:-.17em;margin:0 .35em 0 0;overflow:visible'; p.setAttribute('d', d); p.setAttribute('stroke', 'currentColor'); p.setAttribute('stroke-width', '1.8'); p.setAttribute('stroke-linejoin', 'round'); p.setAttribute('stroke-linecap', 'round'); p.setAttribute('fill', 'none'); s.appendChild(p); return s; }
  function press(a, fn) { a.setAttribute('role', 'button'); a.addEventListener('click', function (e) { e.preventDefault(); e.stopPropagation(); fn(); }); a.addEventListener('keydown', function (e) { if (e.key === ' ') { e.preventDefault(); fn(); } }); return a; }
  function skin() { var cs = getComputedStyle(D.body), bg = cs.backgroundColor, none = /^(transparent|rgba\(.*, 0\))$/; if (none.test(bg)) bg = getComputedStyle(D.documentElement).backgroundColor; if (none.test(bg)) bg = 'Canvas';
    /* a page whose text sits on paper over a dark room: keep our own text readable */
    function lum(c) { var m = String(c).match(/^rgba?\((\d+)[, ]+(\d+)[, ]+(\d+)/); return m ? (m[1] * .3 + m[2] * .59 + m[3] * .11) / 255 : null; } var ink = cs.color, a = lum(ink), b = lum(bg); if (a !== null && b !== null && Math.abs(a - b) < .35) ink = b < .5 ? '#f3efe6' : '#1a1a1a';
    return 'font:400 .95rem/1.45 ' + cs.fontFamily + ';color:' + ink + ';background:' + bg + ';letter-spacing:normal;text-transform:none;text-align:start;'; }
  var PLAIN = 'font:inherit;color:inherit;background:none;border:0;cursor:pointer;';
  function sheet(title, fill) {
    var box = el('div', {}), c = el('button', { type: 'button', 'aria-label': 'Close', style: PLAIN + 'position:absolute;top:.7rem;right:.8rem;font-size:1.3rem;line-height:1;padding:.3rem' }, '×');
    var d = el('dialog', { 'aria-label': title, style: skin() + 'box-sizing:border-box;width:min(34rem,calc(100vw - 2rem));max-height:80vh;overflow:auto;margin:auto;padding:1.3rem 1.4rem;border:1px solid currentColor;border-radius:8px' }, [el('b', { style: 'display:block;font-size:1.15rem;margin:0 2rem .4rem 0' }, title), box, c]);
    c.addEventListener('click', function () { d.close(); }); d.addEventListener('click', function (e) { e.stopPropagation(); if (e.target === d || e.target.closest('a')) d.close(); }); d.addEventListener('close', function () { d.remove(); });
    fill(box); D.body.appendChild(d); d.showModal();
  }
  function copier(text) { var b = el('button', { type: 'button', style: PLAIN + 'flex:none;border:1px solid currentColor;border-radius:6px;padding:.3rem .8rem;font-weight:600' }, 'Copy'); b.addEventListener('click', function () { var ok = function () { b.textContent = 'Copied'; setTimeout(function () { b.textContent = 'Copy'; }, 1600); }, old = function () { var t = el('textarea', {}); t.value = text; b.after(t); t.select(); try { D.execCommand('copy'); ok(); } catch (e) {} t.remove(); }; if (navigator.clipboard) navigator.clipboard.writeText(text).then(ok, old); else old(); }); return b; }
  var LINE = 'display:flex;gap:1rem;justify-content:space-between;align-items:baseline;padding:.4rem 0;border-top:1px solid color-mix(in srgb,currentColor 20%,transparent)';

  /* ---- this page ---- */
  function here() { return location.pathname.replace(/index\.html$/, '') + (HASH ? location.hash : ''); }
  /* data-hash on the script tag, for sites that route by #: "title" (the page title changes), "h1" or "id" say how to name a view */
  function name() { var t = (D.title || here()).replace(/^[^\p{L}\p{N}"“(]+/u, '').replace(/^Home — /, ''), h = ''; t = t.replace(/^(.+) — \1$/, '$1'); try { h = decodeURIComponent(location.hash.replace(/^#\/?/, '')); } catch (e) {} if (!h || !HASH || HASH === 'title') return t; var q = HASH === 'h1' && D.querySelector('main h1'), n = q ? q.textContent.trim() : h.split('/').pop().replace(/^e-/, '').replace(/-/g, ' '); return n.charAt(0).toUpperCase() + n.slice(1) + ' — ' + t; }

  /* ---- bookmarks ---- */
  function read() { try { var l = JSON.parse(localStorage.getItem(KEY) || '[]'); return Array.isArray(l) ? l.filter(function (b) { return b && typeof b.u === 'string' && /^\/(?!\/)/.test(b.u); }) : []; } catch (e) { return []; } }
  function write(l) { try { localStorage.setItem(KEY, JSON.stringify(l)); return true; } catch (e) { return false; } }
  function toggle() { var u = here(), l = read(), n = l.filter(function (b) { return b.u !== u; }); if (n.length === l.length) n.unshift({ u: u, t: name(), d: new Date().toISOString().slice(0, 10) }); if (!write(n)) alert('This browser is not letting the page save bookmarks.'); refresh(); }
  function refresh() {
    live = live.filter(function (m) { return m.mark.isConnected; }); var u = here(), l = read(), on = l.some(function (b) { return b.u === u; });
    live.forEach(function (m) { m.mark.setAttribute('aria-pressed', String(on)); m.word.textContent = on ? 'Bookmarked' : 'Bookmark'; m.flag.setAttribute('fill', on ? 'currentColor' : 'none'); m.list.style.display = l.length ? '' : 'none'; m.list.textContent = 'My bookmarks (' + l.length + ')'; });
  }
  function shelf() {
    sheet('My bookmarks', function fill(box) {
      var l = read(), g = {}; box.textContent = ''; box.appendChild(el('p', { style: 'margin:0 0 .9rem;opacity:.75;font-size:.85rem' }, l.length ? 'Kept in this browser only, for every guide on this site.' : 'Nothing saved yet. Use the Bookmark button at the foot of any page.'));
      l.forEach(function (b) { var k = b.u.split('/')[1] || 'home'; if (/\.html$|^#|^blog$/.test(k)) k = 'home'; (g[k] = g[k] || []).push(b); });
      Object.keys(g).sort().forEach(function (k) {
        box.appendChild(el('div', { style: 'font-weight:700;margin:.9rem 0 .15rem;text-transform:capitalize' }, k.replace(/-/g, ' ')));
        g[k].forEach(function (b) { var x = el('button', { type: 'button', 'aria-label': 'Remove ' + b.t, style: PLAIN + 'flex:none;font-size:.82rem;text-decoration:underline;opacity:.75' }, 'Remove'); x.addEventListener('click', function () { write(read().filter(function (q) { return q.u !== b.u; })); fill(box); refresh(); }); box.appendChild(el('div', { style: LINE }, [el('a', { href: b.u, style: 'color:inherit;min-width:0;overflow-wrap:anywhere' }, String(b.t)), x])); });
      });
    });
  }

  /* ---- share ---- */
  function share() {
    var u = location.origin + here(), t = name(), e = encodeURIComponent;
    sheet('Share this page', function (box) {
      box.appendChild(el('div', { style: 'display:flex;gap:.8rem;align-items:center;margin:.3rem 0 .9rem' }, [el('input', { readonly: '', value: u, 'aria-label': 'Link to this page', style: 'flex:1;min-width:0;font:inherit;font-size:.85rem;color:inherit;background:none;border:1px solid color-mix(in srgb,currentColor 35%,transparent);border-radius:6px;padding:.35rem .6rem' }), copier(u)]));
      [['LinkedIn', 'https://www.linkedin.com/sharing/share-offsite/?url=' + e(u)], ['X', 'https://x.com/intent/post?text=' + e(t) + '&url=' + e(u)], ['WhatsApp', 'https://wa.me/?text=' + e(t + ' ' + u)], ['Reddit', 'https://www.reddit.com/submit?title=' + e(t) + '&url=' + e(u)], ['Hacker News', 'https://news.ycombinator.com/submitlink?u=' + e(u) + '&t=' + e(t)], ['Email', 'mailto:?subject=' + e(t) + '&body=' + e(u)]].forEach(function (s) { box.appendChild(el('div', { style: LINE }, [el('a', { href: s[1], target: s[0] === 'Email' ? null : '_blank', rel: 'noopener', style: 'color:inherit' }, s[0])])); });
      if (navigator.share) { var m = el('button', { type: 'button', style: PLAIN + 'text-decoration:underline;padding:0' }, 'Another app…'); m.addEventListener('click', function () { navigator.share({ title: t, url: u }).catch(function () {}); }); box.appendChild(el('div', { style: LINE }, [m])); }
    });
  }

  /* ---- cite ---- */
  function cite() {
    var u = location.origin + here(), t = name(), now = new Date(), M = ['January', 'February', 'March', 'April', 'May', 'June', 'July', 'August', 'September', 'October', 'November', 'December'], y = (new Date(D.lastModified).getFullYear() || now.getFullYear()), when = M[now.getMonth()] + ' ' + now.getDate() + ', ' + now.getFullYear();
    var id = 'singh' + y + (here().split('/').filter(Boolean).pop() || 'guides').replace(/\.html$/, '').replace(/[^a-zA-Z0-9]+/g, ''), T = t.replace(/([&%#_$])/g, '\\$1');
    var F = [['Text (APA)', 'Singh, K. (' + y + '). ' + t + '. Retrieved ' + when + ', from ' + u], ['BibTeX', '@misc{' + id + ',\n  author       = {Singh, Karamjot},\n  title        = {{' + T + '}},\n  year         = {' + y + '},\n  howpublished = {\\url{' + u + '}},\n  note         = {Accessed: ' + now.toISOString().slice(0, 10) + '}\n}']];
    sheet('Cite this page', function (box) { F.forEach(function (f) { box.appendChild(el('div', { style: 'display:flex;justify-content:space-between;align-items:center;margin:.9rem 0 .4rem' }, [el('b', {}, f[0]), copier(f[1])])); box.appendChild(el('div', { style: 'white-space:pre-wrap;overflow-wrap:anywhere;font-size:.85rem;padding:.7rem .8rem;border-radius:6px;background:color-mix(in srgb,currentColor 7%,transparent);' + (f[0] === 'BibTeX' ? 'font-family:ui-monospace,monospace;font-size:.78rem' : '') }, f[1])); }); });
  }

  /* ---- visitors: an eye and a number; hover, focus or tap for the five busiest countries ---- */
  function eye(after) {
    if (!seen || !(seen.total > 0)) return; var tip = null, e = el('span', { tabindex: '0', role: 'img', 'aria-label': seen.total.toLocaleString('en-US') + ' visitors. ' + (seen.top || []).map(function (c) { return c.name + ' ' + Math.round(c.count / seen.total * 100) + '%'; }).join(', '), style: 'display:inline-block;position:relative;font-size:.82rem;opacity:.65;cursor:default;white-space:nowrap;border:0' }, [icon(I.eye), seen.total.toLocaleString('en-US')]);
    function show() {
      if (tip) return; tip = el('span', { 'aria-hidden': 'true', style: skin() + 'position:fixed;z-index:9999;display:grid;grid-template-columns:auto 1fr auto auto;gap:.35rem .8rem;align-items:center;font-size:.82rem;padding:.7rem .9rem;border:1px solid currentColor;border-radius:8px;pointer-events:none;white-space:nowrap' });
      (seen.top || []).slice(0, 5).forEach(function (c) { var ok = /^[A-Z]{2}$/.test(c.id); tip.appendChild(ok ? el('img', { src: '/assets/flags/' + c.id.toLowerCase() + '.svg', alt: '', width: '20', height: '15', style: 'display:block;margin:0;width:20px;height:15px;border:0' }) : el('span', {}, '')); tip.appendChild(el('span', {}, c.name)); tip.appendChild(el('span', { style: 'text-align:right;font-variant-numeric:tabular-nums' }, c.count.toLocaleString('en-US'))); tip.appendChild(el('span', { style: 'text-align:right;opacity:.7;font-variant-numeric:tabular-nums' }, Math.round(c.count / seen.total * 100) + '%')); });
      if (!tip.children.length) tip.appendChild(el('span', { style: 'grid-column:1/-1' }, 'Visitors to all the guides')); D.body.appendChild(tip); var r = e.getBoundingClientRect(), q = tip.getBoundingClientRect(); tip.style.left = Math.max(8, Math.min(innerWidth - q.width - 8, r.left + r.width / 2 - q.width / 2)) + 'px'; tip.style.top = (r.top - q.height - 8 > 0 ? r.top - q.height - 8 : r.bottom + 8) + 'px';
    }
    function hide() { if (tip) tip.remove(); tip = null; } e.addEventListener('mouseenter', show); e.addEventListener('mouseleave', hide); e.addEventListener('focus', show); e.addEventListener('blur', hide); e.addEventListener('click', show); W.addEventListener('scroll', hide, { passive: true }); after.after(' ', e);
  }
  function visitors() {
    if (location.hostname !== 'divine-benevolence.github.io' || !W.fetch) return; /* only on the live site */
    fetch('/assets/visitors.json').then(function (r) { return r.ok ? r.json() : null; }).then(function (v) {
      if (!v) return; seen = v; live.forEach(function (m) { eye(m.list); });
      if (/^[a-z0-9-]+$/.test(v.code || '') && !navigator.webdriver && navigator.doNotTrack !== '1' && !navigator.globalPrivacyControl) new Image().src = 'https://' + v.code + '.goatcounter.com/count?p=' + encodeURIComponent(location.pathname) + '&t=' + encodeURIComponent(D.title) + '&r=' + encodeURIComponent(D.referrer) + '&rnd=' + Math.random().toString(36).slice(2, 8);
    }).catch(function () {});
  }

  /* mount(root): put the bar after every feedback link inside root */
  function mount(root) {
    (root || D).querySelectorAll('a[href*="github.com/"][href*="/issues/new"]').forEach(function (a) {
      if (a.dataset.bar) return; a.dataset.bar = '1'; var cls = a.className, st = 'margin-inline-end:' + (cls ? '.5rem' : '1rem') + ';white-space:nowrap'; a.style.marginInlineEnd = cls ? '.5rem' : '1rem';
      function item(kids, at) { return el('a', Object.assign({ class: cls || null, style: st, href: '#' }, at || {}), kids); }
      var star = item([icon(I.star), 'Star on GitHub'], { href: a.href.split('/issues/new')[0], target: '_blank', rel: 'noopener', title: 'Opens the repository. Press Star at the top right.' });
      var flag = icon(I.flag), word = el('span', {}, 'Bookmark'), mark = press(item([flag, word]), toggle), list = press(item([]), shelf);
      a.after(' ', star, ' ', mark, ' ', press(item([icon(I.share), 'Share']), share), ' ', press(item([icon(I.cite), 'Cite']), cite), ' ', list);
      live.push({ mark: mark, word: word, flag: flag.firstChild, list: list }); eye(list);
    }); refresh();
  }
  W.GuideFoot = { mount: mount };
  W.addEventListener('storage', function (e) { if (e.key === KEY) refresh(); }); W.addEventListener('hashchange', refresh); W.addEventListener('popstate', refresh);
  if (HASH) D.addEventListener('click', function () { setTimeout(refresh, 60); }); /* some sites move without a hashchange */
  function start() { mount(); visitors(); }
  if (D.readyState === 'loading') D.addEventListener('DOMContentLoaded', start); else start();
})(window, document);
