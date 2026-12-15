// Frame of the symresp documentation: show one page per address, mark the menu, outline, search.
(function () {
  var pages = Array.prototype.slice.call(document.querySelectorAll('article.page'));
  var menu = document.getElementById('menu');

  // mathematics: the build draws it; one built without node still holds \( ... \) and \[ ... \] as text
  document.querySelectorAll('.math-i, .math-d').forEach(function (el) {
    if (el.querySelector('.katex')) return;
    var src = el.textContent, display = el.classList.contains('math-d');
    try { katex.render(src.slice(2, -2), el, { displayMode: display, throwOnError: false }); } catch (e) {}
  });

  function show() {
    var name = decodeURIComponent(location.hash.slice(1)) || 'map';
    var target = document.getElementById(name);
    var page = document.getElementById('page-' + name) || (target && target.closest('article.page')) || pages[0];
    pages.forEach(function (p) { p.hidden = p !== page; });
    var id = page.id.slice(5);
    menu.querySelectorAll('a').forEach(function (a) { a.classList.toggle('on', a.dataset.page === id); });
    menu.classList.remove('open');
    document.title = page.dataset.title + ' · symresp';
    if (target && target.closest('article.page') === page && target !== page) target.scrollIntoView();
    else window.scrollTo(0, 0);
    mark();
  }
  window.addEventListener('hashchange', show);

  // outline on the right
  document.querySelectorAll('.toc a').forEach(function (a) {
    a.addEventListener('click', function () { location.hash = a.dataset.target; });
  });
  function mark() {
    var page = pages.filter(function (p) { return !p.hidden; })[0];
    if (!page) return;
    var current = null;
    page.querySelectorAll('h2[id]').forEach(function (h) { if (h.getBoundingClientRect().top < 120) current = h.id; });
    page.querySelectorAll('.toc a').forEach(function (a) { a.classList.toggle('on', a.dataset.target === current); });
  }
  window.addEventListener('scroll', mark, { passive: true });

  document.getElementById('menubtn').addEventListener('click', function () { menu.classList.toggle('open'); });

  // search: one entry per section of every page
  var index = [];
  pages.forEach(function (p) {
    var col = p.querySelector('.col'), head = null, text = [];
    function flush() {
      var body = text.join(' ').replace(/\s+/g, ' ').trim();
      if (body) index.push({ page: p.dataset.title, kind: p.dataset.kind, section: head ? head.textContent : '',
        href: '#' + (head ? head.id : p.id.slice(5)), text: body, low: body.toLowerCase() });
      text = [];
    }
    Array.prototype.forEach.call(col.children, function (el) {
      if (el.tagName === 'H2') { flush(); head = el; return; }
      var copy = el.cloneNode(true);
      copy.querySelectorAll('.katex').forEach(function (k) { k.remove(); });
      text.push(copy.textContent);
    });
    flush();
  });
  var q = document.getElementById('q'), hits = document.getElementById('hits');
  function esc(s) { return s.replace(/[&<>]/g, function (c) { return { '&': '&amp;', '<': '&lt;', '>': '&gt;' }[c]; }); }
  function search() {
    var term = q.value.trim().toLowerCase();
    if (term.length < 2) { hits.hidden = true; return; }
    var found = [];
    index.forEach(function (e) {
      var title = (e.page + ' ' + e.section).toLowerCase();
      var at = e.low.indexOf(term), inTitle = title.indexOf(term) >= 0;
      if (at < 0 && !inTitle) return;
      var from = Math.max(0, at - 40);
      var snip = at < 0 ? e.text.slice(0, 110) : (from ? '…' : '') + e.text.slice(from, at + term.length + 70);
      found.push({ e: e, rank: inTitle ? 0 : 1, snip: snip });
    });
    found.sort(function (a, b) { return a.rank - b.rank; });
    hits.innerHTML = found.length ? found.slice(0, 14).map(function (f) {
      return '<a href="' + f.e.href + '"><b>' + esc(f.e.kind) + '</b> ' + esc(f.e.page) +
        (f.e.section ? ' · ' + esc(f.e.section) : '') + '<span>' + esc(f.snip) + '…</span></a>';
    }).join('') : '<div class="none">No page contains “' + esc(q.value.trim()) + '”.</div>';
    hits.hidden = false;
  }
  q.addEventListener('input', search);
  q.addEventListener('focus', search);
  q.addEventListener('keydown', function (ev) {
    if (ev.key === 'Escape') { hits.hidden = true; q.blur(); }
    if (ev.key === 'Enter') { var first = hits.querySelector('a'); if (first) { location.hash = first.getAttribute('href'); hits.hidden = true; } }
  });
  hits.addEventListener('click', function () { hits.hidden = true; q.value = ''; });
  document.addEventListener('click', function (ev) { if (!ev.target.closest('.search')) hits.hidden = true; });

  show();
})();
