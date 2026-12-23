/* Renders $…$ and $$…$$ with the KaTeX copy in assets/vendor/katex, so formulas never depend on an outside server.
   tools/test_math.js uses the same options to check every formula in the built site. */
(function (root) {
  'use strict';
  var OPTIONS = {
    delimiters: [{ left: '$$', right: '$$', display: true }, { left: '\\[', right: '\\]', display: true },
                 { left: '\\(', right: '\\)', display: false }, { left: '$', right: '$', display: false }],
    ignoredTags: ['script', 'noscript', 'style', 'textarea', 'pre', 'code', 'option'],
    throwOnError: false
  };

  /* Plain-text maths outside $…$ (algorithm lines, step notes, technique cards): a_j, W_{l,b}, a^α, 2^(b−1) → real sub- and superscripts.
     The base must be one letter, a bracket or bar, or a named operator, so identifiers such as lm_head and Q4_K_M stay as they are. */
  var SCRIPT = /(^|[^\p{L}\p{M}\p{N}_])(argmax|argmin|max|min|mean|softmax|cycles|SVD|SIMD|PE|[\p{L}Σ∇]\p{M}*)(?=[_^])|([)\]|‖²³]|\p{N}(?=\^))(?=[_^])/u;
  var ARG = /^([_^])(?:\{([^{}]*)\}|\(([^()]*)\)|(lm_head|(?:(?!ᵀ)[\p{L}\p{M}\p{Nd}½*∗])+))/u;
  var esc = function (t) { return t.replace(/&/g, '&amp;').replace(/</g, '&lt;').replace(/>/g, '&gt;'); };
  function pseudo(t) {
    var out = '', rest = t, m, a, hit = false;
    while ((m = SCRIPT.exec(rest))) {
      var end = m.index + m[0].length; out += esc(rest.slice(0, end)); rest = rest.slice(end);
      while ((a = ARG.exec(rest)) && !(a[1] === '_' && a[3] !== undefined)) {
        var arg = a[2] !== undefined ? a[2] : a[3] !== undefined ? a[3] : a[4], tag = a[1] === '_' ? 'sub' : 'sup';
        out += '<' + tag + '>' + (pseudo(arg) || esc(arg)) + '</' + tag + '>'; rest = rest.slice(a[0].length); hit = true;
      }
      if (/^[_^]/.test(rest)) { out += esc(rest.charAt(0)); rest = rest.slice(1); }
    }
    return hit ? out + esc(rest) : null;
  }
  function scripts(el) {
    if (!el) return;
    var w = document.createTreeWalker(el, NodeFilter.SHOW_TEXT), n, todo = [];
    while ((n = w.nextNode())) if (/[_^]/.test(n.nodeValue) && !n.parentNode.closest('script,style,textarea,pre,code,svg,option,.katex')) todo.push(n);
    todo.forEach(function (n) { var h = pseudo(n.nodeValue); if (h) { var s = document.createElement('span'); s.className = 'ps'; s.innerHTML = h; n.parentNode.replaceChild(s, n); } });
  }

  if (typeof module !== 'undefined' && module.exports) { module.exports = { OPTIONS: OPTIONS, pseudo: pseudo }; return; }
  root.MOMath = { scripts: scripts };
  function run() {
    var m = document.getElementById('main') || document.body;
    if (root.renderMathInElement) root.renderMathInElement(m, OPTIONS);
    scripts(m);
  }
  if (document.readyState === 'loading') document.addEventListener('DOMContentLoaded', run); else run();
})(typeof window !== 'undefined' ? window : this);
