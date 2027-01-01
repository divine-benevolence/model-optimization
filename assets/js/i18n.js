/* ══════════════════════════════════════════════════════════════════════
   LANGUAGES: this guide in the reader's own language.

   English lives in the chapters, the layout and the scripts, exactly as
   before. This file swaps it on screen, block by block: a paragraph, a
   heading, a table cell or a label of a lab is looked up as a whole, with
   its links, bold words, code and formulas as numbered places in it, so a
   translation can put them in its own order. Text that a lab writes later
   is looked up too, before it is painted. What the dictionaries do not
   know stays in English: an edited paragraph is never wrong, only not yet
   translated.

   The file is the same in every guide: change it everywhere at once.

     <script src=".../i18n.js" data-dict="/some-guide/i18n/" data-base="/some-guide"></script>
   in <head>, before anything else that runs, without defer. A page reads
   i18n/<lang>/common.js and i18n/<lang>/<page>.js. Both are generated:
   see "Languages" in the README of divine-benevolence.github.io.

   The choice is kept in localStorage under 'site-lang', which the home page
   and every guide share (one origin). ?lang=zh in an address chooses too.

   A key is the hash of the block's text. In that text, and in its
   translation, <a/> <b/> … are things left as they are (code, formulas,
   pictures, numbers in bold) and <c>…</c> is an element with words in it.
   A key that starts with # stands for a text in which only the numbers
   change; its translation has {0} {1} … for them.

   Left alone: <pre>, <code>, formulas, the titles of sources, and anything
   inside translate="no".
   ══════════════════════════════════════════════════════════════════════ */
(function (W, D) {
  'use strict';
  const KEY = 'site-lang', me = D.currentScript, root = D.documentElement;
  const LANGS = {
    en: { name: 'English', tag: 'en' },
    zh: { name: '简体中文', tag: 'zh-Hans', colon: '：', offer: ['本页有中文版', '用中文阅读', '不用了'],
      note: '本页由机器翻译，仅供参考；如有出入，以英文原文为准。', original: '查看英文原文' },
  };
  const ok = l => Object.prototype.hasOwnProperty.call(LANGS, l);
  const saved = () => { try { return localStorage.getItem(KEY); } catch (e) { return null; } };
  const save = l => { try { localStorage.setItem(KEY, l); } catch (e) { /* private mode */ } };

  const asked = new URLSearchParams(location.search).get('lang');
  if (ok(asked)) save(asked);
  const pick = () => { const l = saved(); return ok(l) ? l : 'en'; };      /* a language the home page has and this guide has not: English */
  const lang = ok(asked) ? asked : pick(), L = LANGS[lang];

  const DICT = me.getAttribute('data-dict'), BASE = me.getAttribute('data-base') || '', VER = new URL(me.src).search;
  const page = (decodeURI(location.pathname).replace(BASE, '').replace(/^\/+|\/+$/g, '').replace(/(^|\/)index(\.html)?$/, '').replace(/\.html$/, '').replace(/\//g, '--')) || 'index';

  /* ── the text of a block ── */
  const WORD = /\p{L}{2}/u;
  const UNIT = /[\d.,]+\s?(?:[µumnk]?s|[KMGTPE]i?B?(?:\/s)?|[kMGT]?Hz|[kMGT]?W|[kmGT]?b(?:it)?\/s|[nµumck]m|dB|pJ|nJ|mJ|kWh|MWh|fps|px|[TGPE]?FLOPS?|°C)(?![\p{L}\d])/gu;       /* 12 ms and 80 GB/s are the same in every language */
  const MATH = /\$\$[\s\S]+?\$\$|\\\([\s\S]+?\\\)|\\\[[\s\S]+?\\\]|(?<![\\$\w])\$(?![\s$])(?:[^$\\\n]|\\.)*?(?<![\s\\])\$(?![\d$])/g;
  const SKIP = 'script,style,noscript,template,pre,code,kbd,samp,textarea,math,canvas,iframe,mjx-container,.katex,.MathJax,[translate="no"]';
  const BLOCK = 'img,br,hr,input,select,button,video,audio,svg,table,ul,ol,dl,div,p,section,article,figure,figcaption,blockquote,details,summary,nav,header,footer,aside,form,fieldset,label,h1,h2,h3,h4,h5,h6';
  const ATTRS = ['title', 'aria-label', 'placeholder', 'alt', 'aria-valuetext', 'data-tip', 'data-label'];
  const esc = s => s.replace(/&/g, '&amp;').replace(/</g, '&lt;'), unesc = s => s.replace(/&lt;/g, '<').replace(/&amp;/g, '&');
  const tag = i => (i > 25 ? String.fromCharCode(96 + (i / 26 | 0)) : '') + String.fromCharCode(97 + i % 26);
  /* a source keeps its own title: links to other sites, and the first and the author column of a table of sources */
  const AWAY = 'a[href^="http"]:not([href*="divine-benevolence"]):not([href^="https://github.com"])';
  const heads = t => t.i18nHeads || (t.i18nHeads = t.tHead && t.tHead.rows[0] ? Array.from(t.tHead.rows[0].cells, c => c.textContent.trim()) : []);
  const cited = e => {
    if (e.matches(AWAY)) return true;
    if (e.tagName !== 'TD') return false;
    const h = heads(e.closest('table'));
    return !!h[e.cellIndex] && /^(source|paper|title|work|reference|book)s?$/i.test(h[0]) && (e.cellIndex === 0 || /author|link|venue/i.test(h[e.cellIndex]));
  };
  const wordy = s => WORD.test(s) && (!/\d/.test(s) || WORD.test(s.replace(UNIT, ' ')));
  const fixed = e => e.matches(SKIP) || e.matches(BLOCK) || cited(e) || !wordy(e.textContent);

  /* the words of a text node outside its formulas */
  const words = s => wordy(s.indexOf('$') < 0 && s.indexOf('\\') < 0 ? s : s.replace(MATH, ' '));

  function read(el) {
    const nodes = [];
    const walk = e => {
      let out = '';
      e.childNodes.forEach(n => {
        if (n.nodeType === 3) {
          const v = n.nodeValue;
          let at = 0, m;
          MATH.lastIndex = 0;
          while ((m = MATH.exec(v))) { out += esc(v.slice(at, m.index)) + '<' + tag(nodes.length) + '/>'; nodes.push(m[0]); at = m.index + m[0].length; }
          out += esc(v.slice(at));
        } else if (n.nodeType === 1) {
          const t = tag(nodes.length);
          nodes.push(n);
          out += fixed(n) ? '<' + t + '/>' : '<' + t + '>' + walk(n) + '</' + t + '>';
        }
      });
      return out;
    };
    const text = walk(el);
    return { text: text.replace(/\s+/g, ' ').trim(), nodes, pre: /^\s/.test(text) ? ' ' : '', post: /\s$/.test(text) ? ' ' : '' };
  }

  /* ── looking up ── */
  const dict = new Map(), seen = new Map();
  const NUM = /\d+(?:[.,]\d+)*/g;
  function hash(s) {                                           /* cyrb53 */
    let a = 0xdeadbeef, b = 0x41c6ce57;
    for (let i = 0; i < s.length; i++) { const c = s.charCodeAt(i); a = Math.imul(a ^ c, 2654435761); b = Math.imul(b ^ c, 1597334677); }
    a = Math.imul(a ^ (a >>> 16), 2246822507) ^ Math.imul(b ^ (b >>> 13), 3266489909);
    b = Math.imul(b ^ (b >>> 16), 2246822507) ^ Math.imul(a ^ (a >>> 13), 3266489909);
    return (4294967296 * (2097151 & b) + (a >>> 0)).toString(36);
  }
  const EDGE = /^([^\p{L}\p{N}<&(\[{“"‘'.$#@]*)([\s\S]*?)([\s↗→↓←↑▸▾▶:]*)$/u;
  function find(s) {
    let r = dict.get(hash(s));
    if (r !== undefined) return r;
    const n = s.match(NUM);
    if (n && (r = dict.get('#' + hash(s.replace(NUM, '#')))) !== undefined) return r.replace(/\{(\d+)\}/g, (_, i) => n[i]);
    return null;
  }
  function look(s, nodes) {
    if (!wordy(s.replace(/<\/?[a-z]+\/?>/g, ' '))) return null;
    let r = seen.get(s);
    if (r !== undefined) return r;
    const m = EDGE.exec(s);
    r = find(m[2]);
    if (r === null && m[2].includes(' · ') && !m[2].includes('<')) {
      const parts = m[2].split(' · '), to = parts.map(p => look(p));
      if (to.some(p => p !== null)) r = to.map((p, i) => p === null ? parts[i] : p).join(' · ');
    }
    if (r === null && W.__i18nMiss) W.__i18nMiss(m[2], nodes);
    if (r !== null) r = m[1] + (m[3][0] === ':' ? r.replace(/[。.]$/, '') : r) + (L.colon ? m[3].replace(':', L.colon) : m[3]);
    if (seen.size > 5000) seen.clear();
    seen.set(s, r);
    return r;
  }

  /* ── the page ── */
  function put(el, to, nodes) {
    const used = [], frag = [];
    const stack = [[null, frag]];
    const re = /<([!/]?)([a-z]+)(\/?)>|([^<]+)/g;
    const at = t => t.length === 1 ? t.charCodeAt(0) - 97 : (t.charCodeAt(0) - 96) * 26 + t.charCodeAt(1) - 97;
    let m;
    while ((m = re.exec(to))) {
      const top = stack[stack.length - 1][1];
      if (m[4]) { top.push(unesc(m[4])); continue; }
      const i = at(m[2]);
      if (m[1] === '!') { used[i] = 1; continue; }              /* <!b/>: left out on purpose */
      if (m[1]) { const [n, kids] = stack.pop(); if (!n || n !== nodes[i]) return; frag.todo = (frag.todo || []).concat([[n, kids]]); continue; }
      if (!(i in nodes) || used[i]) return;
      used[i] = 1;
      top.push(nodes[i]);
      if (!m[3]) stack.push([nodes[i], []]);
    }
    if (stack.length > 1 || used.filter(Boolean).length !== nodes.length) return;   /* a place is missing: leave the English */
    (frag.todo || []).forEach(([n, kids]) => n.replaceChildren(...kids));
    if (frag.length === 1 && typeof frag[0] === 'string' && el.childNodes.length === 1 && el.firstChild.nodeType === 3) el.firstChild.nodeValue = frag[0];
    else el.replaceChildren(...frag);
  }

  function attrs(e) {
    for (const a of ATTRS) {
      const v = e.getAttribute(a);
      if (!v || !WORD.test(v)) continue;
      const r = look(esc(v.replace(/\s+/g, ' ').trim()));
      if (r !== null && unesc(r) !== v) e.setAttribute(a, unesc(r));
    }
  }
  function visit(el) {
    if (el.nodeType !== 1 || el.matches(SKIP)) return;
    attrs(el);
    if (el.tagName === 'TABLE') heads(el);                     /* in English, before they are translated */
    if (cited(el)) return;
    if (!el.firstChild) return;
    let own = false;
    for (const n of el.childNodes) if (n.nodeType === 3 && words(n.nodeValue)) { own = true; break; }
    if (own) {
      if (getComputedStyle(el).whiteSpace === 'pre') return;      /* a line of code that is no <pre> */
      const b = read(el), r = look(b.text, b.nodes);
      if (r !== null) put(el, b.pre + r + b.post, b.nodes);
      b.nodes.forEach(n => { if (n.nodeType === 1) { if (fixed(n)) visit(n); else attrs(n); } });
    } else Array.from(el.children).forEach(visit);
  }

  let watcher = null, begun = false;
  function digest(list) {
    const todo = new Set();
    for (const r of list) {
      const t = r.target;
      if (r.type === 'attributes') { if (t.isConnected && !t.closest(SKIP)) attrs(t); continue; }
      if (r.type === 'characterData') { if (t.parentElement) todo.add(t.parentElement); continue; }
      let text = false;
      r.addedNodes.forEach(n => { if (n.nodeType === 3) text = text || WORD.test(n.nodeValue); });
      if (text) todo.add(t); else r.addedNodes.forEach(n => { if (n.nodeType === 1) todo.add(n); });
    }
    todo.forEach(e => { if (e.isConnected && !e.closest(SKIP)) visit(e); });
    watcher.takeRecords();                                     /* our own changes */
  }
  function start() {                                            /* once: when the page is there, or earlier by GUIDE_I18N.now() */
    if (begun || (lang === 'en' && !W.__i18nMiss)) return;
    begun = true;
    visit(D.body);
    const title = D.querySelector('head > title');
    if (title) visit(title);
    root.classList.remove('i18n-wait');
    watcher = new MutationObserver(digest);
    watcher.observe(D.body, { subtree: true, childList: true, characterData: true, attributes: true, attributeFilter: ATTRS });
  }

  /* ── the button ── beside the palette; both are an icon and nothing else */
  const el = (t, c, s) => { const n = D.createElement(t); if (c) n.className = c; if (s) n.textContent = s; return n; };
  function go(l) {
    save(l);
    const u = new URL(location.href);
    if (u.searchParams.has('lang')) { u.searchParams.delete('lang'); location.replace(u); if (u.hash) location.reload(); } else location.reload();
  }
  function face() {
    const mine = D.querySelector('[data-lang-open]'), beside = mine || D.querySelector('#prefsOpen');      /* a page without a palette brings its own button */
    D.head.appendChild(el('style', '', `
.i18n-btn svg { display: block; }
.i18n-menu, .i18n-offer { position: fixed; z-index: 9999; box-sizing: border-box; background: var(--i18n-bg); color: var(--i18n-fg); border: 1px solid color-mix(in srgb, currentColor 25%, transparent);
  border-radius: 12px; box-shadow: 0 18px 50px -18px rgba(0,0,0,.4); padding: 6px; width: min(220px, calc(100vw - 24px)); font: 400 15px/1.4 system-ui, sans-serif; text-align: start; }
.i18n-menu[hidden] { display: none; }
.i18n-menu button { display: flex; width: 100%; min-height: 44px; align-items: center; gap: 10px; padding: 8px 12px; border: 0; border-radius: 8px; background: none; color: inherit; font: inherit; cursor: pointer; }
.i18n-menu button:hover { background: color-mix(in srgb, currentColor 8%, transparent); }
.i18n-menu button::before { content: ''; width: 14px; flex: none; }
.i18n-menu button[aria-checked="true"] { font-weight: 600; }
.i18n-menu button[aria-checked="true"]::before { content: '✓'; }
.i18n-tight { gap: 2px !important; }
.i18n-row { display: flex; gap: 8px; margin: 0 0 12px; }
.i18n-row button { flex: 1; min-height: 40px; border: 1px solid color-mix(in srgb, currentColor 30%, transparent); border-radius: 8px; background: none; color: inherit; font: 400 15px/1.2 system-ui, sans-serif; cursor: pointer; }
.i18n-row button[aria-pressed="true"] { border-color: currentColor; font-weight: 600; }
.i18n-offer { padding: 14px 16px; width: min(290px, calc(100vw - 24px)); }
.i18n-offer p { margin: 0 0 10px; }
.i18n-offer button { min-height: 36px; margin-inline-end: 6px; padding: 6px 14px; border: 1px solid color-mix(in srgb, currentColor 30%, transparent); border-radius: 999px; background: none; color: inherit; font: inherit; cursor: pointer; }
.i18n-offer button.yes { background: var(--i18n-fg); color: var(--i18n-bg); }
.i18n-note { margin: .6em 0 1.4em; font-size: .82em; line-height: 1.6; opacity: .75; }
.i18n-note button { padding: 0; border: 0; background: none; color: inherit; font: inherit; text-decoration: underline; text-underline-offset: 3px; cursor: pointer; }`));
    function row() {
      const r = el('div', 'i18n-row');
      r.setAttribute('translate', 'no');
      r.setAttribute('role', 'group');
      r.setAttribute('aria-label', btn.title);
      Object.keys(LANGS).forEach(l => { const b = el('button', '', LANGS[l].name); b.type = 'button'; b.lang = LANGS[l].tag; b.setAttribute('aria-pressed', String(l === lang)); b.addEventListener('click', () => { if (l !== lang) go(l); }); r.appendChild(b); });
      return r;
    }
    const paint = box => {
      let e = D.body, c = '';
      for (; e; e = e.parentElement) { c = getComputedStyle(e).backgroundColor; if (c && c !== 'transparent' && !/, 0\)$/.test(c)) break; c = ''; }
      box.style.setProperty('--i18n-bg', c || 'Canvas');
      box.style.setProperty('--i18n-fg', getComputedStyle(D.body).color);
    };
    const hang = (box, r) => { box.style.left = Math.max(12, Math.min(r.right - box.offsetWidth, root.clientWidth - box.offsetWidth - 12)) + 'px'; box.style.top = (r.bottom + 8) + 'px'; };
    if (!beside) return;
    const btn = mine || el('button', beside.className);
    btn.classList.add('i18n-btn');
    btn.type = 'button';
    btn.title = lang === 'zh' ? '语言' : 'Language';
    btn.setAttribute('aria-label', btn.title);
    btn.setAttribute('aria-haspopup', 'menu');
    btn.setAttribute('aria-expanded', 'false');
    btn.setAttribute('translate', 'no');
    btn.innerHTML = '<svg viewBox="0 0 24 24" width="19" height="19" fill="none" stroke="currentColor" stroke-width="1.6" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="M3.500 6h9M8 3.800V6m3 0c-.9 3.600-3.600 6.400-7 7.800M5.600 8.800c1.100 2.200 3 3.900 5.400 4.900M12 20.200l4.300-10 4.300 10m-1.400-3.200h-5.800"/></svg>';
    if (!mine) beside.before(btn);
    /* a phone's bar may have no room for one button more: then closer together, or else as a row in the palette's own panel */
    const panel = !mine && D.getElementById(beside.getAttribute('aria-controls') || 'prefs'), full = () => beside.offsetWidth && beside.getBoundingClientRect().right > root.clientWidth - 2;
    if (!mine && full()) { btn.parentElement.classList.add('i18n-tight'); if (full() && panel) { btn.remove(); btn.parentElement || beside.parentElement.classList.remove('i18n-tight'); panel.prepend(row()); } }
    const menu = el('div', 'i18n-menu');
    menu.setAttribute('role', 'menu');
    menu.setAttribute('translate', 'no');
    menu.setAttribute('aria-label', btn.title);
    menu.hidden = true;
    const items = Object.keys(LANGS).map(l => {
      const b = el('button', '', LANGS[l].name);
      b.type = 'button';
      b.lang = LANGS[l].tag;
      b.setAttribute('role', 'menuitemradio');
      b.setAttribute('aria-checked', String(l === lang));
      b.addEventListener('click', () => { if (l === lang) open(false); else go(l); });
      menu.appendChild(b);
      return b;
    });
    D.body.appendChild(menu);
    function open(show) {
      menu.hidden = !show;
      btn.setAttribute('aria-expanded', String(show));
      if (show) { paint(menu); hang(menu, btn.getBoundingClientRect()); items[Object.keys(LANGS).indexOf(lang)].focus({ preventScroll: true }); }
    }
    btn.addEventListener('click', e => { e.stopPropagation(); open(menu.hidden); });
    menu.addEventListener('keydown', e => {
      const i = items.indexOf(D.activeElement), to = { ArrowDown: i + 1, ArrowUp: i - 1 + items.length, Home: 0, End: items.length - 1 }[e.key];
      if (to !== undefined) { e.preventDefault(); items[to % items.length].focus(); }
      else if (e.key === 'Escape' || e.key === 'Tab') { open(false); btn.focus({ preventScroll: true }); }
      e.stopPropagation();
    });
    D.addEventListener('click', e => { if (!menu.hidden && !menu.contains(e.target)) open(false); });
    W.addEventListener('resize', () => { if (!menu.hidden) hang(menu, btn.getBoundingClientRect()); });

    /* once, to a browser that asks for a language we have; any answer is final */
    if (saved() === null && !W.__i18nMiss) {
      const w = (navigator.languages || [navigator.language || 'en']).map(x => String(x).slice(0, 2).toLowerCase()).find(ok);
      if (w && w !== 'en') setTimeout(() => {
        if (saved() !== null || !menu.hidden) return;
        const box = el('div', 'i18n-offer'), o = LANGS[w].offer, y = el('button', 'yes', o[1]), n = el('button', '', o[2]);
        box.lang = LANGS[w].tag;
        box.setAttribute('role', 'region');
        box.setAttribute('aria-label', o[0]);
        box.setAttribute('translate', 'no');
        y.addEventListener('click', () => go(w));
        n.addEventListener('click', () => { save('en'); box.remove(); });
        box.append(el('p', '', o[0]), y, n);
        D.body.appendChild(box);
        paint(box);
        hang(box, (btn.isConnected ? btn : beside).getBoundingClientRect());
      }, 1200);
    }
  }
  function note() {                                            /* a translation by a machine says so */
    if (!L.note || W.__i18nMiss) return;
    const p = el('p', 'i18n-note', L.note + ' '), b = el('button', '', L.original);
    p.setAttribute('translate', 'no');
    b.type = 'button';
    b.addEventListener('click', () => go('en'));
    p.appendChild(b);
    const h = page !== 'index' && D.querySelector('article h1, main h1'), f = D.querySelector('footer');
    if (h && !h.closest('header, [class*="hero"]')) h.after(p); else if (f) f.appendChild(p); else if (h) h.after(p);
  }

  W.GUIDE_I18N = { lang, page, add: o => { for (const k in o) dict.set(k, o[k]); }, hash, read, now: start, get size() { return dict.size; } };

  if (lang !== 'en') {
    root.lang = L.tag;
    D.head.appendChild(el('style', '', `
html.i18n-wait body { visibility: hidden; }
html:lang(zh) { --i18n-cjk: 'PingFang SC', 'Microsoft YaHei', 'Noto Sans SC', 'Noto Sans CJK SC'; }
html:lang(zh) body :not(pre *, code *, .katex *, mjx-container *) { font-style: normal !important; }
html:lang(zh) body { line-break: strict; overflow-wrap: break-word; }
html:lang(zh) :is(h1, h2, h3) { line-height: 1.25 !important; text-wrap: balance; }
html.i18n-home:lang(zh) h1 { zoom: .8; word-break: keep-all; overflow-wrap: break-word; }
html:lang(zh) :is(p, li, td, h1, h2, h3, h4, summary, figcaption, button, a, span) { letter-spacing: normal; }`));
    root.classList.add('i18n-wait');
    if (page === 'index') root.classList.add('i18n-home');
    setTimeout(() => root.classList.remove('i18n-wait'), 4000);
    for (const f of ['common', page]) D.write('<script src="' + DICT + lang + '/' + encodeURIComponent(f) + '.js' + VER + '"><\/script>');
  }
  D.addEventListener('DOMContentLoaded', () => { start(); face(); if (lang !== 'en') { if (dict.size) note(); } });

  const follow = () => { if (pick() !== lang) location.reload(); };                     /* chosen in another tab, or before coming Back */
  W.addEventListener('storage', e => { if (e.key === KEY) follow(); });
  W.addEventListener('pageshow', e => { if (e.persisted) follow(); });
}(window, document));
