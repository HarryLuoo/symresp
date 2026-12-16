"""Build the symresp documentation as one HTML file: docs/symresp-docs.html.

    PYTHONPATH=src <python with symresp's packages and `markdown`> docs/_source/build.py

Sources (style-guide.md says how a page is typed):
  tutorial/, how-to/, reference/, explanation/
                        one Markdown file per page, listed in TEXT_PAGES; a file that does not exist is left out
  src/symresp/*.py      the comment block of each function in STAGES and of each class in OBJECTS is its
                        reference page
  style.css, app.js     the frame (menu, search, outline) in the visual style of the html notes
Every python block of every page runs in one session, the tutorial's first. The build stops if a block
raises an error, so a page that is built is a page whose code ran.
"""
import ast
import base64
import contextlib
import html
import importlib
import inspect
import io
import json
import os
import re
import shutil
import subprocess
import sys
import time
import warnings

import markdown

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
RUNS = os.path.join(ROOT, 'tests', 'fixtures', 'symresp-runs')
CACHE = os.path.expanduser('~/.cache/html-notes')
sys.path.insert(0, os.path.join(ROOT, 'src'))


# ---------------------------------------------------------------- build-time KaTeX math prerender
_MATH_DELIMS = [('\\[', '\\]', True), ('\\(', '\\)', False)]
_HTML_TOKENS = re.compile(
    r'(<(script|style|textarea)\b.*?</\2\s*>|<!--.*?-->|<[A-Za-z/!](?:"[^"]*"|\'[^\']*\'|[^\'">])*>)',
    re.S | re.I,
)
_NO_MATH_TAGS = ('pre', 'code', 'noscript', 'option')
_KATEX_NODE = (
    "const katex = require(process.argv[1]); let s = '';"
    "process.stdin.on('data', d => s += d).on('end', () => process.stdout.write(JSON.stringify("
    "JSON.parse(s).map(([tex, display]) => katex.renderToString(tex, {displayMode: display, throwOnError: false})))));"
)


def _end_of_math(right, text, start):
    i, level = start, 0
    while i < len(text):
        if level <= 0 and text.startswith(right, i):
            return i
        if text[i] == '\\':
            i += 1
        elif text[i] == '{':
            level += 1
        elif text[i] == '}':
            level -= 1
        i += 1
    return -1


def _split_math(text):
    out, left = [], re.compile('|'.join(re.escape(l) for l, _, _ in _MATH_DELIMS))
    while True:
        m = left.search(text)
        if not m:
            break
        if m.start() > 0:
            out.append((False, text[:m.start()], False))
            text = text[m.start():]
        l, r, display = next(d for d in _MATH_DELIMS if text.startswith(d[0]))
        end = _end_of_math(r, text, len(l))
        if end == -1:
            break
        out.append((True, text[len(l):end], display))
        text = text[end + len(r):]
    if text:
        out.append((False, text, False))
    return out


def prerender_math(page):
    """Draw the page's math with KaTeX at build time via node; falls back to client-side KaTeX if unavailable."""
    node = shutil.which('node')
    katex_js = os.path.join(CACHE, 'https___cdnjs.cloudflare.com_ajax_libs_KaTeX_0.16.9_katex.min.js')
    if not node or not os.path.exists(katex_js):
        print('node or cached katex.min.js not found: math is drawn when the page opens')
        return page
    parts, skip, jobs, out = _HTML_TOKENS.split(page), 0, [], []
    for i in range(0, len(parts), 3):
        text = parts[i]
        segs = _split_math(html.unescape(text)) if skip == 0 and ('\\(' in text or '\\[' in text) else []
        if any(is_math for is_math, _, _ in segs):
            jobs += [[t, display] for is_math, t, display in segs if is_math]
            out.append(segs)
        else:
            out.append(text)
        if i + 1 < len(parts):
            tok = parts[i + 1]
            out.append(tok)
            m = re.match(r'<(/?)([A-Za-z]+)', tok)
            if m and m.group(2).lower() in _NO_MATH_TAGS:
                skip = max(0, skip + (-1 if m.group(1) else 1))
    if not jobs:
        return page
    run = subprocess.run([node, '-e', _KATEX_NODE, katex_js], input=json.dumps(jobs),
                         capture_output=True, text=True, encoding='utf-8', check=True)
    rendered = iter(json.loads(run.stdout))

    def text_node(segs):
        return ''.join(f'<span>{next(rendered)}</span>' if is_math else html.escape(t, quote=False)
                       for is_math, t, _ in segs)

    return ''.join(p if isinstance(p, str) else text_node(p) for p in out)

STAGES = [
    (1, 'Crystal and symmetry', ['crystal.prepare_crystal', 'crystal.prepare_crystal_from_arrays']),
    (2, 'Allowed response', ['symmetry_tensors.allowed_tensors', 'symmetry_tensors.tensor_constraint',
                             'symmetry_tensors.project_tensor', 'symmetry_tensors.symmetry_violation']),
    (3, 'Symmetric model', ['tb.build_model']),
    (4, 'Parameter values and Wannier90', ['tb.fit_eigenpairs', 'tb.fit_bands', 'tb.fit_bands_traces',
                                           'tb.export_wannier90', 'wb_bridge.load_wannier90',
                                           'wb_bridge.to_wannierberri']),
    (5, 'Response', ['responses.compute_responses', 'responses.kubo_streda']),
]
ORDER = [f for _, _, fs in STAGES for f in fs]
STAGE_OF = {f: (n, title) for n, title, fs in STAGES for f in fs}
SECTIONS = ['Physics', 'Parameters', 'Returns', 'Example', 'Check', 'Limits']
OBJECT_SECTIONS = ['Attributes', 'Example']
# Markdown pages by kind, in menu order. A kind with no page has no group in the menu.
TEXT_PAGES = {
    'tutorial': ['ruo2'],
    'how-to': ['install', 'magndata', 'allowed-responses', 'values-from-a-published-model',
               'fit-with-spin-and-orbital-weights', 'load-a-wannier90-model', 'check-a-result'],
    'reference': ['spglib', 'magnetictb', 'wannierberri', 'conventions', 'validation-cases'],
    'explanation': [],
}
KIND_TITLE = {'tutorial': 'Tutorial', 'how-to': 'How-to guides', 'reference': 'Reference', 'explanation': 'Explanation'}
# Objects: class -> (stage, the functions that produce it, the functions that use it)
OBJECTS = {
    'crystal.PreparedCrystal': (1, ['crystal.prepare_crystal', 'crystal.prepare_crystal_from_arrays'],
                                ['symmetry_tensors.allowed_tensors', 'symmetry_tensors.tensor_constraint',
                                 'tb.build_model', 'wb_bridge.load_wannier90']),
    'symmetry_tensors.TensorSpec': (2, [], ['symmetry_tensors.tensor_constraint', 'symmetry_tensors.project_tensor',
                                            'symmetry_tensors.symmetry_violation']),
    'symmetry_tensors.TensorConstraint': (2, ['symmetry_tensors.allowed_tensors', 'symmetry_tensors.tensor_constraint'],
                                          []),
    'tb.TBModel': (3, ['tb.build_model'], ['tb.fit_eigenpairs', 'tb.fit_bands', 'tb.fit_bands_traces',
                                           'tb.export_wannier90', 'wb_bridge.to_wannierberri',
                                           'responses.compute_responses', 'responses.kubo_streda']),
    'tb.FitResult': (4, ['tb.fit_eigenpairs', 'tb.fit_bands', 'tb.fit_bands_traces'],
                     ['responses.compute_responses', 'responses.kubo_streda']),
    'wb_bridge.WannierModel': (4, ['wb_bridge.load_wannier90'], ['tb.fit_eigenpairs', 'wb_bridge.to_wannierberri',
                                                                'responses.compute_responses', 'responses.kubo_streda']),
    'responses.ResponseResult': (5, ['responses.compute_responses', 'responses.kubo_streda'], []),
}
PUBLIC = {f.split('.')[-1]: f for f in ORDER}          # bare public name -> module.name
TUTORIAL = 'tutorial-ruo2'


def shown(full):
    """'tb.fit_bands' -> 'fit_bands'; 'tb.TBModel.bands' -> 'TBModel.bands': the name a user types after `sr.`."""
    return '.'.join(full.split('.')[1:])


def page_id(full):
    if full in OBJECTS:
        return 'object-' + full.split('.')[1].lower()
    return re.sub(r'[^a-z0-9]+', '-', shown(full).lower()).strip('-')


# ---------------------------------------------------------------- text -> HTML
def md_html(text, links):
    """Markdown with $math$ kept as \\( \\) and \\[ \\] for prerender_math and `module.function` turned into links."""
    store = []

    def keep(m):
        body = m.group(1) if m.group(1) is not None else m.group(2)
        display = m.group(1) is not None
        store.append(('\\[' + body + '\\]') if display else ('\\(' + body + '\\)'))
        return f'@@MATH{len(store) - 1}@@'
    text = re.sub(r'\$\$(.+?)\$\$|\$([^$\n]+?)\$', keep, text, flags=re.S)
    out = markdown.markdown(text, extensions=['tables'], lazy_ol=False)
    out = re.sub(r'<p>(@@MATH\d+@@)</p>', r'\1', out)

    def back(m):
        s = store[int(m.group(1))]
        cls = 'math-d' if s.startswith('\\[') else 'math-i'
        tag = 'div' if cls == 'math-d' else 'span'
        return f'<{tag} class="{cls}">{html.escape(s)}</{tag}>'
    out = re.sub(r'@@MATH(\d+)@@', back, out)

    def link(m):
        name = html.unescape(m.group(1))
        key = links.get(name)
        return f'<a class="fn" href="#{key}"><code>{m.group(1)}</code></a>' if key else m.group(0)
    out = re.sub(r'<code>([^<]+)</code>', link, out)
    return out.replace('<table>', '<div class="tablewrap"><table>').replace('</table>', '</table></div>')


def run_block(code, ns):
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf), warnings.catch_warnings():
        warnings.simplefilter('ignore')
        exec(compile(code, '<docs>', 'exec'), ns)
    return buf.getvalue().rstrip()


FENCE = re.compile(r'^([ \t]*)```(\w*)[ \t]*\n(.*?)^[ \t]*```[ \t]*$', re.S | re.M)
BLOCK = re.compile(r'^:::[ \t]*(statement|derivation)[ \t]*(.*?)\n(.*?)^:::[ \t]*$', re.S | re.M)


def prose(text, links):
    """Markdown, with the blocks `::: statement Label` and `::: derivation`, each closed by a line `:::`."""
    out, pos = [], 0
    for m in BLOCK.finditer(text):
        if text[pos:m.start()].strip():
            out.append(md_html(text[pos:m.start()], links))
        kind, label, inner = m.group(1), m.group(2).strip(), md_html(m.group(3), links)
        if kind == 'statement':
            out.append(f'<div class="statement"><div class="stlabel">{md_html(label, {})[3:-4]}</div>{inner}</div>')
        else:
            out.append(f'<details class="derivation"><summary>{html.escape(label) or "Derivation"}</summary>{inner}</details>')
        pos = m.end()
    if text[pos:].strip():
        out.append(md_html(text[pos:], links))
    return '\n'.join(out)


def render(text, ns, links):
    """Prose and fenced blocks. A python block is run and followed by what it printed; a block in any
    other language is shown and not run."""
    out, pos = [], 0
    for m in FENCE.finditer(text):
        if text[pos:m.start()].strip():
            out.append(prose(text[pos:m.start()], links))
        indent, lang = m.group(1), m.group(2)
        code = '\n'.join(line[len(indent):] if line.startswith(indent) else line
                         for line in m.group(3).rstrip().split('\n'))
        out.append(f'<pre class="code">{html.escape(code)}</pre>')
        if lang == 'python':
            printed = run_block(code, ns)
            if printed:
                out.append(f'<pre class="code out">{html.escape(printed)}</pre>')
        pos = m.end()
    if text[pos:].strip():
        out.append(prose(text[pos:], links))
    return '\n'.join(out)


# ---------------------------------------------------------------- who calls whom
def call_graph():
    """{full name: set of callers}, {full name: set of callees}, over the package's own functions."""
    pkg = os.path.join(ROOT, 'src', 'symresp')
    mods = [f[:-3] for f in os.listdir(pkg) if f.endswith('.py') and f != '__init__.py']
    defs = {}                                   # (module, bare name) -> full name
    trees = {}
    for m in mods:
        trees[m] = ast.parse(open(os.path.join(pkg, m + '.py'), encoding='utf-8').read())
        for node in trees[m].body:
            if isinstance(node, ast.FunctionDef):
                defs[(m, node.name)] = f'{m}.{node.name}'
            if isinstance(node, ast.ClassDef):
                for sub in node.body:
                    if isinstance(sub, ast.FunctionDef):
                        defs[(m, sub.name)] = f'{m}.{node.name}.{sub.name}'
    callers, callees = {}, {}
    for m in mods:
        alias, imported = {}, {}                # `from . import x as y`: y -> x; `from .x import f as g`: g -> full name
        for node in ast.walk(trees[m]):
            if isinstance(node, ast.ImportFrom) and node.level == 1:
                for a in node.names:
                    if node.module is None:
                        alias[a.asname or a.name] = a.name
                    elif (node.module, a.name) in defs:
                        imported[a.asname or a.name] = defs[(node.module, a.name)]
        funcs = []
        for node in trees[m].body:
            if isinstance(node, ast.FunctionDef):
                funcs.append((f'{m}.{node.name}', node))
            if isinstance(node, ast.ClassDef):
                funcs += [(f'{m}.{node.name}.{s.name}', s) for s in node.body if isinstance(s, ast.FunctionDef)]
        for full, node in funcs:
            for call in ast.walk(node):
                if not isinstance(call, ast.Call):
                    continue
                f = call.func
                target = None
                if isinstance(f, ast.Name):
                    target = defs.get((m, f.id)) or imported.get(f.id)
                elif isinstance(f, ast.Attribute) and isinstance(f.value, ast.Name) and f.value.id in alias:
                    target = defs.get((alias[f.value.id], f.attr))
                if target and target != full:
                    callers.setdefault(target, set()).add(full)
                    callees.setdefault(full, set()).add(target)
    return callers, callees


# ---------------------------------------------------------------- pages
def text_page(kind, stem, ns, links):
    """One Markdown file as a page. On a tutorial, a heading `## 3. Title` is step 3."""
    text = open(os.path.join(HERE, kind, stem + '.md'), encoding='utf-8').read()
    text = re.sub(r'<!--.*?-->', '', text, flags=re.S).lstrip()
    title = re.match(r'# (.+)\n', text).group(1).strip()
    pid = f'{kind}-{stem}'
    own = {k: v for k, v in links.items() if v != pid}
    chunks = re.split(r'^## (.+)$', text.split('\n', 1)[1], flags=re.M)
    out = [f'<h1>{md_html(title, {})[3:-4]}</h1>', '<div class="lead">' + render(chunks[0], ns, own) + '</div>']
    toc, steps = [], {}
    for i in range(1, len(chunks), 2):
        head, sec = chunks[i].strip(), chunks[i + 1]
        m = re.match(r'(\d+)\. (.+)', head)
        anchor = f'{pid}-s{i // 2 + 1}'
        if m:
            out.append(f'<h2 id="{anchor}" data-step="Step {m.group(1)}">{md_html(m.group(2), {})[3:-4]}</h2>')
            for fn in re.findall(r'\bsr\.(\w+)\(', sec):
                if fn in PUBLIC:
                    steps.setdefault(PUBLIC[fn], m.group(1))
        else:
            out.append(f'<h2 id="{anchor}">{md_html(head, {})[3:-4]}</h2>')
        toc.append((anchor, (f'{m.group(1)}. {m.group(2)}' if m else head)))
        out.append(render(sec, ns, own))
    first = chunks[0].strip().split('\n\n')[0]
    summary = re.sub(r'<[^>]+>', '', md_html(first, {}))
    return dict(id=pid, kind=KIND_TITLE[kind], title=title, html='\n'.join(out), toc=toc, summary=summary), steps


def resolve(full):
    parts = full.split('.')
    mod = importlib.import_module('symresp.' + parts[0])
    obj = mod
    for p in parts[1:]:
        obj = getattr(obj, p)
    return obj


def reference_page(full, ns, links, callers, callees, steps):
    obj = resolve(full)
    doc = inspect.getdoc(obj)
    summary, rest = doc.split('\n\n', 1)
    summary = ' '.join(summary.split())
    sig = str(inspect.signature(obj)).replace('(self, ', '(').replace('(self)', '()')
    sig = re.sub(r"<function [^>]+>", '...', sig)
    sig = re.sub(r"(: |-> )'([^']+)'", r'\1\2', sig)       # annotations written as strings
    name = shown(full)
    line = f'{name}{sig}'
    if len(line) > 72:                                    # break a long signature after commas
        args = sig[1:-1].split(', ')
        pad = ' ' * (len(name) + 1)
        rows, cur = [], ''
        for a in args:
            if cur and len(pad + cur + a) > 70:
                rows.append(cur.rstrip())
                cur = ''
            cur += a + ', '
        rows.append(cur.rstrip(', '))
        line = name + '(' + ('\n' + pad).join(rows) + ')'
    src_file = os.path.relpath(inspect.getsourcefile(obj), ROOT)
    n, stage = STAGE_OF[full]

    def names(group):
        doc_first = sorted(group, key=lambda f: (f not in ORDER, f))
        return ', '.join(f'<a class="fn" href="#{page_id(f)}"><code>{shown(f)}</code></a>' if f in ORDER
                         else f'<code>{shown(f)}</code>' for f in doc_first if not shown(f).split('.')[-1].startswith('_'))
    facts = [f'<span><b>Stage {n}</b> {stage}</span>']
    if full in steps:
        facts.append(f'<span><b>Tutorial</b> <a href="#{TUTORIAL}">step {steps[full]}</a></span>')
    if names(callers.get(full, ())):
        facts.append(f'<span><b>Called by</b> {names(callers[full])}</span>')
    if names(callees.get(full, ())):
        facts.append(f'<span><b>Calls</b> {names(callees[full])}</span>')
    facts.append(f'<span><b>Source</b> <code>{src_file}</code></span>')
    out = [f'<h1><code>{name}</code></h1>',
           f'<pre class="code sig">{html.escape(line)}</pre>',
           f'<p class="summary">{md_html(summary, links)[3:-4]}</p>',
           '<div class="facts">' + ''.join(facts) + '</div>']
    toc = []
    chunks = re.split(r'^## (.+)$', rest, flags=re.M)
    heads = [h.strip() for h in chunks[1::2]]
    assert heads == SECTIONS, (full, heads)
    for i in range(1, len(chunks), 2):
        head = chunks[i].strip()
        anchor = f'{page_id(full)}-{head.lower()}'
        toc.append((anchor, head))
        out.append(f'<h2 id="{anchor}">{head}</h2>')
        own = {k: v for k, v in links.items() if v != page_id(full)}
        out.append(render(chunks[i + 1], ns, own))
    return dict(id=page_id(full), kind='Reference', title=name, html='\n'.join(out), toc=toc,
                summary=summary, stage=n)


def object_page(full, ns, links):
    """The comment block of a class: one sentence, then Attributes and Example."""
    cls = resolve(full)
    doc = inspect.cleandoc(cls.__dict__.get('__doc__') or '')
    summary, rest = doc.split('\n\n', 1)
    summary = ' '.join(summary.split())
    name = full.split('.')[1]
    stage, made_by, used_by = OBJECTS[full]

    def names(group):
        return ', '.join(f'<a class="fn" href="#{page_id(f)}"><code>{shown(f)}</code></a>' for f in group)
    facts = [f'<span><b>Stage {stage}</b> {dict((n, t) for n, t, _ in STAGES)[stage]}</span>']
    if made_by:
        facts.append(f'<span><b>Produced by</b> {names(made_by)}</span>')
    if used_by:
        facts.append(f'<span><b>Used by</b> {names(used_by)}</span>')
    facts.append(f'<span><b>Source</b> <code>{os.path.relpath(inspect.getsourcefile(cls), ROOT)}</code></span>')
    pid = page_id(full)
    own = {k: v for k, v in links.items() if v != pid}
    out = [f'<h1><code>{name}</code></h1>', f'<p class="summary">{md_html(summary, own)[3:-4]}</p>',
           '<div class="facts">' + ''.join(facts) + '</div>']
    toc = []
    chunks = re.split(r'^## (.+)$', rest, flags=re.M)
    heads = [h.strip() for h in chunks[1::2]]
    assert heads == OBJECT_SECTIONS, (full, heads)
    for i in range(1, len(chunks), 2):
        head = chunks[i].strip()
        anchor = f'{pid}-{head.lower()}'
        toc.append((anchor, head))
        out.append(f'<h2 id="{anchor}">{head}</h2>')
        out.append(render(chunks[i + 1], ns, own))
    return dict(id=pid, kind='Reference', title=name, html='\n'.join(out), toc=toc, summary=summary, stage=stage)


PHYSICS_GUIDE = 'study/symresp-paper/symresp_physics_guide.pdf'


def map_page(pages):
    info = {p['id']: p for p in pages}

    def to(pid, text):
        return f'<a href="#{pid}">{text}</a>' if pid in info else text

    def fn(full):
        q = info[page_id(full)]
        return (f'<a class="mapfn" href="#{q["id"]}"><code>{q["title"]}</code>'
                f'<span>{md_html(q["summary"], {})[3:-4]}</span></a>')

    def obj(full, text):
        return f'<div class="mapobj"><b>{to(page_id(full), shown(full))}</b><span>{text}</span></div>'

    def stage(n, fns, program=None, extra=''):
        label = f'Stage {n}<br>{dict((m, t) for m, t, _ in STAGES)[n]}'
        if program:
            label += '<br>calls ' + to('reference-' + program.lower(), program)
        return (f'<div class="mapstage"><div class="maplabel">{label}</div>'
                f'<div class="mapfns">{"".join(fn(f) for f in fns)}{extra}</div></div>')

    def route(title, *rows):
        return f'<div class="maproute"><div class="maproutehead">{title}</div>{"".join(rows)}</div>'
    tutorial = to(TUTORIAL, md_html(info[TUTORIAL]['title'], {})[3:-4]) if TUTORIAL in info else 'the tutorial'
    rows = [
        '<h1>symresp</h1>',
        '<div class="lead"><p>The package <code>symresp</code> takes a magnetic crystal to symmetry-checked '
        'response tensors in five stages. A grey box is the object that passes from one stage to the next, '
        'and each function between two boxes links to its reference page. Parameter values reach the '
        'response by one of two routes: a symmetric tight-binding model built by MagneticTB, or a Wannier90 '
        'model from a DFT calculation. ' + tutorial + ' takes both routes on RuO₂.</p>'
        '<p>The derivations behind every stage (magnetic symmetry, allowed tensors, symmetric tight-binding '
        f'models, Berry curvature and the response formulas) are in the physics guide, <code>{PHYSICS_GUIDE}</code>.'
        '</p></div>',
        '<div class="map">',
        '<div class="mapobj"><b>structure</b><span>a MAGNDATA <code>.mcif</code>, a <code>.cif</code> or a '
        'POSCAR file, or the arrays of a DFT cell with Cartesian moments</span></div>',
        stage(1, ['crystal.prepare_crystal', 'crystal.prepare_crystal_from_arrays'], 'spglib'),
        obj('crystal.PreparedCrystal', 'the crystal on exact symmetry, its magnetic space group and its operations'),
        stage(2, ['symmetry_tensors.allowed_tensors', 'symmetry_tensors.tensor_constraint']),
        obj('symmetry_tensors.TensorConstraint', 'the components of a response tensor that the magnetic point '
            'group allows, and its projector'),
        '<div class="maproutes">',
        route('Symmetric-model route, from the <code>PreparedCrystal</code>',
              stage(3, ['tb.build_model'], 'MagneticTB'),
              obj('tb.TBModel', 'H(k) as a sum of fixed matrices, each times one named parameter'),
              stage(4, ['tb.fit_eigenpairs', 'tb.fit_bands', 'tb.fit_bands_traces']),
              obj('tb.FitResult', 'one value in eV per parameter, and the misfit')),
        route('DFT route, from a Wannier90 run in the frame of the <code>PreparedCrystal</code>',
              stage(4, ['wb_bridge.load_wannier90'], 'WannierBerri'),
              obj('wb_bridge.WannierModel', 'the Wannier Hamiltonian H(R) and its matrices, checked against the '
                  'crystal; its <code>project_eigenpairs</code> and <code>hamiltonian_k</code> also feed '
                  '<code>fit_eigenpairs</code>'),
              stage(4, ['tb.export_wannier90', 'wb_bridge.to_wannierberri'])),
        '</div>',
        stage(5, ['responses.compute_responses', 'responses.kubo_streda'], 'WannierBerri'),
        obj('responses.ResponseResult', 'each tensor in its unit, with its raw deviation from the allowed form'),
        stage(2, ['symmetry_tensors.symmetry_violation', 'symmetry_tensors.project_tensor']),
        '</div>',
        '<p>The pages are of three kinds. The tutorial runs one material from start to end. A how-to guide '
        'gives the steps to one goal. A reference page states the facts about one function, object or '
        'program. Every Python block on every page ran when the page was built, and the build stops if a '
        'block fails.</p>',
    ]
    return dict(id='map', kind='Map', title='Map', html='\n'.join(rows), toc=[])


# ---------------------------------------------------------------- assembly
def data_uri(path, mime):
    with open(path, 'rb') as f:
        return f'data:{mime};base64,' + base64.b64encode(f.read()).decode()


def fonts_css():
    out = []
    cm = 'https___cdn.jsdelivr.net_gh_aaaakshat_cm-web-fonts_latest_font_Serif_'
    for file, weight, style in (('cmunrm', 'normal', 'normal'), ('cmunbx', 'bold', 'normal'),
                                ('cmunti', 'normal', 'italic'), ('cmunbi', 'bold', 'italic')):
        out.append('@font-face{font-family:"Computer Modern Serif";font-weight:%s;font-style:%s;'
                   'src:url(%s) format("woff")}' % (weight, style, data_uri(os.path.join(CACHE, cm + file + '.woff'), 'font/woff')))
    kx = 'https___cdnjs.cloudflare.com_ajax_libs_KaTeX_0.16.9_'
    css = open(os.path.join(CACHE, kx + 'katex.min.css'), encoding='utf-8').read()

    def font(m):
        urls = m.group(1)
        w2 = re.search(r'url\(fonts/([\w-]+\.woff2)\)', urls).group(1)
        return 'src:url(%s) format("woff2")' % data_uri(os.path.join(CACHE, kx + 'fonts_' + w2), 'font/woff2')
    css = re.sub(r'src:(url\(fonts/[^;}]+)', font, css)
    return '\n'.join(out) + '\n' + css


def main():
    t0 = time.time()
    os.chdir(RUNS)
    links = {}                                  # text in `code` -> page id: `fit_bands`, `sr.fit_bands`, `tb.fit_bands`
    for f in ORDER:
        links[shown(f)] = links['sr.' + shown(f)] = links[f] = page_id(f)
    for f in OBJECTS:
        name = f.split('.')[1]
        links[f] = links[name] = links['sr.' + name] = page_id(f)
        for meth, _ in inspect.getmembers(resolve(f), lambda obj: inspect.isfunction(obj) or inspect.ismethod(obj)):
            if not meth.startswith('_'):
                links[f'{name}.{meth}'] = page_id(f)
    callers, callees = call_graph()
    ns = {}
    import tempfile
    ns.setdefault('tempfile', tempfile)

    def text_pages(kind):
        out, steps = [], {}
        for stem in TEXT_PAGES[kind]:
            if not os.path.exists(os.path.join(HERE, kind, stem + '.md')):
                print(f'{kind}/{stem}.md: no file, left out', flush=True)
                continue
            t1 = time.time()
            page, st = text_page(kind, stem, ns, links)
            steps.update(st)
            out.append(page)
            print(f'{kind}/{stem}: {time.time() - t1:.0f} s', flush=True)
        return out, steps
    tutorials, steps = text_pages('tutorial')
    refs = []
    for f in ORDER:
        t1 = time.time()
        refs.append(reference_page(f, ns, links, callers, callees, steps))
        print(f'{f}: {time.time() - t1:.0f} s', flush=True)
    objects = [object_page(f, ns, links) for f in OBJECTS]
    programs, _ = text_pages('reference')
    howtos, _ = text_pages('how-to')
    explanations, _ = text_pages('explanation')
    everything = tutorials + howtos + programs + objects + refs + explanations
    pages = [map_page(everything)] + everything

    def entry(q, code=False):
        text = f'<code>{html.escape(q["title"])}</code>' if code else md_html(q['title'], {})[3:-4]
        return f'<a href="#{q["id"]}" data-page="{q["id"]}">{text}</a>'
    menu = ['<a href="#map" data-page="map">Map</a>']
    for head, group in (('Tutorial', tutorials), ('How-to guides', howtos)):
        if group:
            menu.append(f'<div class="menuhead">{head}</div>')
            menu += [entry(q) for q in group]
    menu.append('<div class="menuhead">Reference</div>')
    menu += [entry(q) for q in programs] + [entry(q, True) for q in objects]
    by_id = {q['id']: q for q in refs}
    for n, title, fs in STAGES:
        menu.append(f'<div class="menusub">Stage {n} · {title}</div>')
        menu += [entry(by_id[page_id(f)], True) for f in fs]
    if explanations:
        menu.append('<div class="menuhead">Explanation</div>')
        menu += [entry(q) for q in explanations]
    body = []
    for p in pages:
        toc = ''.join(f'<a data-target="{a}">{html.escape(t)}</a>' for a, t in p['toc'])
        body.append(f'<article class="page {p["kind"].split()[0].lower()}" id="page-{p["id"]}" data-title="{html.escape(p["title"])}" '
                    f'data-kind="{p["kind"]}" hidden><div class="col">{p["html"]}</div>'
                    f'<nav class="toc" aria-label="On this page">{("<div>On this page</div>" + toc) if toc else ""}</nav></article>')
    import subprocess
    commit = subprocess.run(['git', 'rev-parse', '--short', 'HEAD'], cwd=ROOT, capture_output=True, text=True).stdout.strip()
    kx = os.path.join(CACHE, 'https___cdnjs.cloudflare.com_ajax_libs_KaTeX_0.16.9_')
    # The doctype is needed: without it a browser reads the file in quirks mode, where KaTeX refuses to draw.
    # The body's math is drawn here by prerender_math; app.js draws only what is still text (build without node).
    page = f'''<!doctype html>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>symresp Documentation</title>
<meta name="claude:viewport-fit-sides" content="cover">
<style>
{fonts_css()}
{open(os.path.join(HERE, 'style.css'), encoding='utf-8').read()}
</style>
<noscript><style>article.page[hidden] {{ display: grid !important; }}</style></noscript>
<header class="bar">
  <button id="menubtn" aria-label="Open the menu">Menu</button>
  <a class="brand" href="#map">symresp <span>documentation</span></a>
  <div class="search"><input id="q" type="search" placeholder="Search the pages" autocomplete="off" aria-label="Search the pages">
  <div id="hits" hidden></div></div>
</header>
<div class="frame">
<nav class="menu" id="menu" aria-label="Pages">{''.join(menu)}</nav>
<main id="main">
{prerender_math(''.join(body))}
<footer>Built {time.strftime('%Y-%m-%d')} from commit {commit} of the symresp repository. Every Python block ran during the build.</footer>
</main>
</div>
<script>{open(kx + 'katex.min.js', encoding='utf-8').read()}</script>
<script>
{open(os.path.join(HERE, 'app.js'), encoding='utf-8').read()}
</script>
'''
    out = os.path.join(ROOT, 'docs', 'symresp-docs.html')
    with open(out, 'w', encoding='utf-8') as f:
        f.write(page)
    print(f'{len(pages)} pages, {os.path.getsize(out) / 1e6:.1f} MB -> {out} ({time.time() - t0:.0f} s)')


if __name__ == '__main__':
    main()
