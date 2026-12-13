"""Tiny SVG helpers for the book's diagrams (inline SVG, styled by the book's CSS)."""
from html import escape

def svg(w, h, body):
    return (f'<svg viewBox="0 0 {w} {h}" xmlns="http://www.w3.org/2000/svg" class="fig">'
            '<defs><marker id="ar" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" '
            'orient="auto-start-reverse"><path d="M0 0L10 5L0 10z" fill="#445"/></marker></defs>'
            + body + '</svg>')

def box(x, y, w, h, label, cls='b1', size=12, sub=None):
    lines = label.split('\n')
    n = len(lines) + (1 if sub else 0)
    out = f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="6" class="{cls}"/>'
    y0 = y + h / 2 - (n - 1) * (size + 2) / 2 + size / 3
    for i, l in enumerate(lines):
        wt = ' font-weight="600"' if i == 0 and (sub or len(lines) > 1) else ''
        out += f'<text x="{x + w / 2}" y="{y0 + i * (size + 2)}" font-size="{size}" text-anchor="middle"{wt}>{escape(l)}</text>'
    if sub:
        out += f'<text x="{x + w / 2}" y="{y0 + len(lines) * (size + 2)}" font-size="{size - 2}" text-anchor="middle" class="sub">{escape(sub)}</text>'
    return out

def text(x, y, s, size=12, anchor='start', cls='', bold=False):
    wt = ' font-weight="700"' if bold else ''
    return f'<text x="{x}" y="{y}" font-size="{size}" text-anchor="{anchor}" class="{cls}"{wt}>{escape(s)}</text>'

def arrow(x1, y1, x2, y2, label='', dash=False, both=False):
    d = ' stroke-dasharray="5 4"' if dash else ''
    ms = ' marker-start="url(#ar)"' if both else ''
    out = f'<line x1="{x1}" y1="{y1}" x2="{x2}" y2="{y2}" class="ln"{d} marker-end="url(#ar)"{ms}/>'
    if label:
        out += f'<text x="{(x1 + x2) / 2 + 4}" y="{(y1 + y2) / 2 - 4}" font-size="10.5" class="sub">{escape(label)}</text>'
    return out

def cap(fig, caption):
    return f'<figure>{fig}<figcaption>{escape(caption)}</figcaption></figure>'

def fill(t, F):
    """Replace @@name@@ markers in an HTML template with the figures in F."""
    for k, v in F.items():
        t = t.replace('@@' + k + '@@', v)
    return t
