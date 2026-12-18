// Header e footer condivisi, pulsanti "copia", tab e indice laterale.
// Nessuna dipendenza: funziona anche aprendo i file con file://.
(function () {
  const REPO = "https://github.com/emanuelepaiano/rustico";
  const page = document.body.dataset.page || "";

  const lang = document.body.dataset.lang || "it";
  const A = document.body.dataset.assets || ""; // prefisso di assets/ ("../" nelle pagine in it/ e en/)
  const OWNER_URL = lang === "en" ? "https://emanuelepaiano.com" : "https://emanuelepaiano.it";

  const T = {
    it: {
      nav: [["install", "Installazione"], ["docs", "Documentazione"], ["examples", "Esempi RTX 3060"], ["tutorial-nvidia", "Tutorial NVIDIA"], ["tutorial-b60", "Tutorial Intel B60"]],
      tag: "Motore di inferenza in Rust per modelli MoE su GPU consumer. Software libero, fatto in Salento.",
      site: "Il sito", project: "Progetto",
      ex: "Esempi su RTX 3060 (6 e 12 GB)", tech: "Documentazione tecnica",
      code: "Codice su GitHub", issues: "Segnala un problema", changelog: "Changelog", license: "Licenza Apache 2.0",
      legal: "Distribuito con licenza Apache&nbsp;2.0 · Non affiliato a llama.cpp, NVIDIA o Qwen.",
      copy: "Copia", copied: "Copiato", err: "Errore",
      switchLabel: "English", switchTitle: "Read this page in English",
    },
    en: {
      nav: [["install", "Install"], ["docs", "Docs"], ["examples", "RTX 3060 examples"], ["tutorial-nvidia", "NVIDIA tutorial"], ["tutorial-b60", "Intel B60 tutorial"]],
      tag: "A Rust inference engine for MoE models on consumer GPUs. Free software, made in Salento (Italy).",
      site: "The site", project: "Project",
      ex: "RTX 3060 examples (6 and 12 GB)", tech: "Technical documentation",
      code: "Code on GitHub", issues: "Report a problem", changelog: "Changelog", license: "Apache 2.0 license",
      legal: "Released under the Apache&nbsp;2.0 license · Not affiliated with llama.cpp, NVIDIA or Qwen.",
      copy: "Copy", copied: "Copied", err: "Error",
      switchLabel: "Italiano", switchTitle: "Leggi questa pagina in italiano",
    },
  }[lang];

  // Le due versioni vivono in it/ e en/, affiancate ad assets/.
  const file = (location.pathname.split("/").pop() || "index.html");
  const other = "../" + (lang === "en" ? "it" : "en") + "/" + file + location.hash;
  const links = T.nav.map(([id, label]) => [id, label, id + ".html"]);

  const nav = links.map(([id, label, href]) =>
    `<a href="${href}" class="px-3 py-2 rounded-md text-sm font-medium ${page === id ? "text-rust-700 bg-lecce-100" : "text-stone-700 hover:text-rust-700"}">${label}</a>`
  ).join("");
  const switcher = `<a href="${other}" title="${T.switchTitle}" hreflang="${lang === "en" ? "it" : "en"}" class="ml-1 px-3 py-1.5 rounded-md text-sm font-medium border border-lecce-300 text-stone-700 hover:text-rust-700">${T.switchLabel}</a>`;

  const header = `
  <header class="sticky top-0 z-40 backdrop-blur bg-lecce-50/85 border-b border-lecce-200">
    <div class="max-w-6xl mx-auto px-4 h-16 flex items-center justify-between">
      <a href="index.html" class="flex items-center gap-2.5 font-bold text-lg text-stone-900">
        <img src="${A}assets/logo.svg" alt="" class="h-8 w-8"> rustico
      </a>
      <nav class="hidden md:flex items-center gap-1">${nav}
        <a href="${REPO}" class="ml-2 inline-flex items-center gap-1.5 px-3 py-1.5 rounded-md text-sm font-semibold bg-stone-900 text-white hover:bg-rust-700">
          <svg viewBox="0 0 16 16" class="h-4 w-4 fill-current" aria-hidden="true"><path d="M8 0C3.58 0 0 3.58 0 8c0 3.54 2.29 6.53 5.47 7.59.4.07.55-.17.55-.38 0-.19-.01-.82-.01-1.49-2.01.37-2.53-.49-2.69-.94-.09-.23-.48-.94-.82-1.13-.28-.15-.68-.52-.01-.53.63-.01 1.08.58 1.23.82.72 1.21 1.87.87 2.33.66.07-.52.28-.87.51-1.07-1.78-.2-3.64-.89-3.64-3.95 0-.87.31-1.59.82-2.15-.08-.2-.36-1.02.08-2.12 0 0 .67-.21 2.2.82a7.5 7.5 0 0 1 4 0c1.53-1.04 2.2-.82 2.2-.82.44 1.1.16 1.92.08 2.12.51.56.82 1.27.82 2.15 0 3.07-1.87 3.75-3.65 3.95.29.25.54.73.54 1.48 0 1.07-.01 1.93-.01 2.2 0 .21.15.46.55.38A8.01 8.01 0 0 0 16 8c0-4.42-3.58-8-8-8z"/></svg>
          GitHub</a>${switcher}
      </nav>
      <button id="menu-btn" class="md:hidden p-2 rounded-md hover:bg-lecce-100" aria-label="Menu" aria-expanded="false">
        <svg class="h-6 w-6" fill="none" stroke="currentColor" stroke-width="2" viewBox="0 0 24 24"><path d="M4 7h16M4 12h16M4 17h16"/></svg>
      </button>
    </div>
    <div id="mobile-nav" class="hidden md:hidden border-t border-lecce-200 px-4 py-2 flex flex-col">${nav}
      <a href="${REPO}" class="px-3 py-2 text-sm font-medium text-stone-700">GitHub</a>
      <a href="${other}" hreflang="${lang === "en" ? "it" : "en"}" class="px-3 py-2 text-sm font-medium text-stone-700">${T.switchLabel}</a></div>
  </header>`;

  const footer = `
  <footer class="border-t border-lecce-200 bg-lecce-100/60 mt-24">
    <div class="max-w-6xl mx-auto px-4 py-10 grid gap-8 md:grid-cols-3 text-sm text-stone-600">
      <div>
        <div class="flex items-center gap-2 font-bold text-stone-900 text-base"><img src="${A}assets/logo.svg" alt="" class="h-6 w-6"> rustico</div>
        <p class="mt-3 leading-relaxed">${T.tag}</p>
      </div>
      <div>
        <div class="font-semibold text-stone-900 mb-2">${T.site}</div>
        <ul class="space-y-1.5">
          <li><a class="hover:text-rust-700" href="install.html">${T.nav[0][1]}</a></li>
          <li><a class="hover:text-rust-700" href="docs.html">${T.nav[1][1]}</a></li>
          <li><a class="hover:text-rust-700" href="examples.html">${T.ex}</a></li>
          <li><a class="hover:text-rust-700" href="tutorial-nvidia.html">${T.nav[3][1]}</a></li>
          <li><a class="hover:text-rust-700" href="tutorial-b60.html">${T.nav[4][1]}</a></li>
          <li><a class="hover:text-rust-700" href="${REPO}/blob/main/docs/tecnica.html">${T.tech}</a></li>
        </ul>
      </div>
      <div>
        <div class="font-semibold text-stone-900 mb-2">${T.project}</div>
        <ul class="space-y-1.5">
          <li><a class="hover:text-rust-700" href="${REPO}">${T.code}</a></li>
          <li><a class="hover:text-rust-700" href="${REPO}/issues">${T.issues}</a></li>
          <li><a class="hover:text-rust-700" href="${REPO}/blob/main/CHANGELOG.md">${T.changelog}</a></li>
          <li><a class="hover:text-rust-700" href="https://www.apache.org/licenses/LICENSE-2.0">${T.license}</a></li>
        </ul>
      </div>
    </div>
    <div class="border-t border-lecce-200 py-4 text-center text-xs text-stone-500">
      © 2026 <a class="hover:text-rust-700 underline" href="${OWNER_URL}">Emanuele Paiano</a> · ${T.legal}
    </div>
  </footer>`;

  document.getElementById("site-header")?.insertAdjacentHTML("afterbegin", header);
  document.getElementById("site-footer")?.insertAdjacentHTML("afterbegin", footer);

  const mb = document.getElementById("menu-btn");
  mb?.addEventListener("click", () => {
    const m = document.getElementById("mobile-nav");
    const open = m.classList.toggle("hidden") === false;
    mb.setAttribute("aria-expanded", open);
  });

  // Pulsante "copia" su ogni blocco di codice.
  document.querySelectorAll("pre.code").forEach((pre) => {
    const b = document.createElement("button");
    b.className = "copy-btn"; b.type = "button"; b.textContent = T.copy;
    b.addEventListener("click", async () => {
      const clone = pre.cloneNode(true);
      clone.querySelector(".copy-btn")?.remove();
      try { await navigator.clipboard.writeText(clone.innerText.trim()); b.textContent = T.copied; }
      catch { b.textContent = T.err; }
      setTimeout(() => (b.textContent = T.copy), 1400);
    });
    pre.appendChild(b);
  });

  // Tab (data-tabs = contenitore, .tab-btn[data-target], .tab-panel[id]).
  document.querySelectorAll("[data-tabs]").forEach((box) => {
    const btns = box.querySelectorAll(".tab-btn");
    const panels = box.querySelectorAll(".tab-panel");
    const show = (id) => {
      btns.forEach((b) => b.setAttribute("aria-selected", b.dataset.target === id));
      panels.forEach((p) => (p.hidden = p.id !== id));
    };
    btns.forEach((b) => b.addEventListener("click", () => { show(b.dataset.target); history.replaceState(null, "", "#" + b.dataset.target); }));
    const fromHash = location.hash.slice(1);
    show([...panels].some((p) => p.id === fromHash) ? fromHash : btns[0].dataset.target);
  });

  // Indice laterale con evidenziazione della sezione corrente.
  const toc = document.querySelector(".toc");
  if (toc && "IntersectionObserver" in window) {
    const map = new Map([...toc.querySelectorAll("a")].map((a) => [a.getAttribute("href").slice(1), a]));
    const io = new IntersectionObserver((es) => {
      es.forEach((e) => { if (e.isIntersecting) { map.forEach((a) => a.classList.remove("active")); map.get(e.target.id)?.classList.add("active"); } });
    }, { rootMargin: "-80px 0px -70% 0px" });
    map.forEach((_, id) => { const el = document.getElementById(id); if (el) io.observe(el); });
  }
})();
