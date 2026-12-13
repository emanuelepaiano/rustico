"""Builds the rustico books (HTML -> PDF through a headless Chromium-based browser).

Usage:  python3 build.py                 # all books
        python3 build.py beginner/en     # a single book/language
Books: beginner, pro   Languages: it, en
Output: rustico-book-<book>.<lang>.pdf in this folder.
"""
import importlib.util, os, shutil, subprocess, sys, tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
BROWSERS = ['google-chrome', 'chromium', 'chromium-browser', 'chrome',
            '/Applications/Google Chrome.app/Contents/MacOS/Google Chrome',
            '/Applications/Brave Browser.app/Contents/MacOS/Brave Browser',
            '/Applications/Chromium.app/Contents/MacOS/Chromium',
            '/Applications/Microsoft Edge.app/Contents/MacOS/Microsoft Edge']

def find_browser():
    env = os.environ.get('CHROME')
    if env: return env
    for b in BROWSERS:
        p = shutil.which(b) or (b if os.path.exists(b) else None)
        if p: return p
    sys.exit('No Chromium-based browser found (set CHROME=/path/to/browser)')

def load(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
    return m

def build(book, lang):
    d = os.path.join(HERE, book, lang)
    meta = load(os.path.join(d, 'meta.py'), f'meta_{book}_{lang}')
    parts = sorted(f for f in os.listdir(d) if f.startswith('part') and f.endswith('.py'))
    bodies = []
    for f in parts:
        m = load(os.path.join(d, f), f'{book}_{lang}_{f[:-3]}')
        bodies.append(m.html(m.figs()))
    css = open(os.path.join(HERE, 'style.css')).read()
    toc = '<ol class="toc">' + ''.join(f'<li><a href="#c{n}"><span>{n}</span>{t}</a></li>' for n, t in meta.TOC) + '</ol>'
    cover = (f'<section class="cover"><div class="cvt">rustico</div><div class="cvs">{meta.SUBTITLE}</div>'
             f'<div class="cvd">{meta.DESC}</div></section>'
             f'<section class="tocpage"><h1 class="plain">{meta.TOC_TITLE}</h1>{toc}</section>')
    html = (f'<!DOCTYPE html><html lang="{lang}"><head><meta charset="utf-8"><title>{meta.TITLE}</title>'
            f'<style>{css}</style></head><body>{cover}{"".join(bodies)}</body></html>')
    out = os.path.join(HERE, f'rustico-book-{book}.{lang}.pdf')
    with tempfile.TemporaryDirectory() as t:
        h = os.path.join(t, 'book.html'); open(h, 'w').write(html)
        subprocess.run([find_browser(), '--headless=new', '--no-sandbox', '--disable-gpu', '--no-pdf-header-footer',
                        f'--print-to-pdf={out}', 'file://' + h], check=True, capture_output=True)
    print('ok', os.path.basename(out), f'{os.path.getsize(out)//1024} KiB')

if __name__ == '__main__':
    targets = sys.argv[1:] or [f'{b}/{l}' for b in ('beginner', 'pro') for l in ('it', 'en')]
    for t in targets:
        b, l = t.split('/'); build(b, l)
