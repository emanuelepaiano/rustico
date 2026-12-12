import subprocess, sys, importlib
sys.path.insert(0, '.')
parts = [importlib.import_module(f'part{i}') for i in range(1, 6)]
bodies = []
for p in parts:
    bodies.append(p.html(p.figs()))
css = open('style.css').read()
toc = [('1','Prima di cominciare'),('2','Teoria minima: come genera un LLM'),('3','Il problema e la mappa del progetto'),('4','GGUF e quantizzazione'),('5','Il tokenizer'),('6','Il modello Qwen4: i blocchi'),('7','Il trait Backend e come si verifica'),('8','I motori di calcolo: CPU e CUDA'),('9','MoE offloading ibrido'),('10','KV cache, contesti lunghi e prefix cache'),('11',"L'engine: scheduler e sampler"),('12','Speculative decoding'),('13','Server, dashboard e router'),('14','Il backend Vulkan (M12)'),('15','Il metodo di lavoro e i risultati'),('16','Percorso di studio e glossario')]
tochtml = '<ol class="toc">' + ''.join(f'<li><a href="#c{n}"><span>{n}</span>{t}</a></li>' for n,t in toc) + '</ol>'
cover = '''<section class="cover"><div class="cvt">rustico</div><div class="cvs">Guida all'architettura per principianti</div>
<div class="cvd">Un motore di inferenza LLM in Rust: come è fatto, perché, e come leggerlo<br>Qwen4-35B-A3B · CPU · CUDA · Vulkan</div></section>
<section class="tocpage"><h1 class="plain">Indice</h1>''' + tochtml + '</section>'
html = f'<!DOCTYPE html><html lang="it"><head><meta charset="utf-8"><title>rustico — Guida all\'architettura</title><style>{css}</style></head><body>{cover}{"".join(bodies)}</body></html>'
open('libro.html','w').write(html)
subprocess.run(['google-chrome','--headless=new','--no-sandbox','--disable-gpu','--no-pdf-header-footer','--print-to-pdf=rustico-libro.pdf','libro.html'],check=True,capture_output=True)
print('ok')
