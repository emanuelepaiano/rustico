// Header e footer condivisi, pulsanti "copia", tab (standard + hero), barre benchmark animate e TOC.
// Nessuna dipendenza: funziona anche aprendo i file con file://.
(function () {
  const REPO = "https://github.com/emanuelepaiano/rustico";
  const page = document.body.dataset.page || "";
  const lang = document.body.dataset.lang || "it";
  const A = document.body.dataset.assets || "";
  const OWNER_URL = lang === "en" ? "https://emanuelepaiano.com" : "https://emanuelepaiano.it";

  const T = {
    it: {
      nav: [
        ["install", "Installazione"],
        ["docs", "Documentazione"],
        ["examples", "RTX 3060"],
        ["tutorial-nvidia", "NVIDIA"],
        ["tutorial-b60", "Intel B60"],
      ],
      tag: "Motore di inferenza in Rust per modelli MoE su GPU consumer e Intel Xe2. Software libero, sfornato in Salento.",
      site: "Guide e pagine",
      project: "Progetto",
      ex: "Esempi su RTX 3060 (6 e 12 GB)",
      tech: "Documentazione tecnica",
      bench: "Benchmark datati (docs/bench)",
      code: "Codice su GitHub",
      issues: "Segnala un problema",
      changelog: "Changelog",
      license: "Licenza Apache 2.0",
      legal: "Distribuito con licenza Apache&nbsp;2.0 · Non affiliato a llama.cpp, NVIDIA, Intel o Qwen.",
      copy: "Copia",
      copied: "Copiato!",
      err: "Errore",
      switchLabel: "EN",
      switchTitle: "Read this page in English",
    },
    en: {
      nav: [
        ["install", "Install"],
        ["docs", "Docs"],
        ["examples", "RTX 3060"],
        ["tutorial-nvidia", "NVIDIA"],
        ["tutorial-b60", "Intel B60"],
      ],
      tag: "A Rust inference engine for MoE models on consumer GPUs and Intel Xe2. Free software, baked in Salento (Italy).",
      site: "Guides & pages",
      project: "Project",
      ex: "RTX 3060 examples (6 & 12 GB)",
      tech: "Technical documentation",
      bench: "Dated benchmarks (docs/bench)",
      code: "Code on GitHub",
      issues: "Report an issue",
      changelog: "Changelog",
      license: "Apache 2.0 license",
      legal: "Released under the Apache&nbsp;2.0 license · Not affiliated with llama.cpp, NVIDIA, Intel or Qwen.",
      copy: "Copy",
      copied: "Copied!",
      err: "Error",
      switchLabel: "IT",
      switchTitle: "Leggi questa pagina in italiano",
    },
  }[lang];

  const file = location.pathname.split("/").pop() || "index.html";
  const other = "../" + (lang === "en" ? "it" : "en") + "/" + file + location.hash;
  const links = T.nav.map(([id, label]) => [id, label, id + ".html"]);

  const nav = links
    .map(
      ([id, label, href]) =>
        `<a href="${href}" class="px-3 py-1.5 rounded-lg text-sm font-semibold transition-colors ${
          page === id
            ? "text-rust-700 bg-rust-100/80 border border-rust-500/20"
            : "text-stone-700 hover:text-rust-600 hover:bg-lecce-100/80"
        }">${label}</a>`
    )
    .join("");

  const switcher = `<a href="${other}" title="${T.switchTitle}" hreflang="${
    lang === "en" ? "it" : "en"
  }" class="ml-1 inline-flex items-center gap-1 px-2.5 py-1.5 rounded-lg text-xs font-bold tracking-wide border border-lecce-300 bg-white/80 text-stone-700 hover:border-rust-500 hover:text-rust-700 transition-colors">${T.switchLabel}</a>`;

  const header = `
  <div class="h-1 w-full" style="background:linear-gradient(90deg,#e5a343 0%,#dc5b22 50%,#96320a 100%)"></div>
  <header class="sticky top-0 z-40 backdrop-blur-md bg-[#fdf9f0]/88 border-b border-lecce-200/90">
    <div class="max-w-6xl mx-auto px-4 h-16 flex items-center justify-between">
      <a href="index.html" class="flex items-center gap-2.5 font-extrabold text-lg tracking-tight text-stone-900 group">
        <img src="${A}assets/logo.svg" alt="" class="h-9 w-9 rounded-lg shadow-sm group-hover:scale-105 transition-transform">
        <span>rustico</span>
        <span class="hidden sm:inline-block text-[11px] font-bold px-2 py-0.5 rounded-full bg-lecce-100 text-rust-700 border border-lecce-300/70">v0.3</span>
      </a>
      <nav class="hidden md:flex items-center gap-1">${nav}
        <a href="${REPO}" class="ml-2 inline-flex items-center gap-1.5 px-3.5 py-1.5 rounded-lg text-sm font-semibold bg-[#1d1612] text-[#fdf9f0] hover:bg-rust-600 transition-colors shadow-sm">
          <svg viewBox="0 0 16 16" class="h-4 w-4 fill-current" aria-hidden="true"><path d="M8 0C3.58 0 0 3.58 0 8c0 3.54 2.29 6.53 5.47 7.59.4.07.55-.17.55-.38 0-.19-.01-.82-.01-1.49-2.01.37-2.53-.49-2.69-.94-.09-.23-.48-.94-.82-1.13-.28-.15-.68-.52-.01-.53.63-.01 1.08.58 1.23.82.72 1.21 1.87.87 2.33.66.07-.52.28-.87.51-1.07-1.78-.2-3.64-.89-3.64-3.95 0-.87.31-1.59.82-2.15-.08-.2-.36-1.02.08-2.12 0 0 .67-.21 2.2.82a7.5 7.5 0 0 1 4 0c1.53-1.04 2.2-.82 2.2-.82.44 1.1.16 1.92.08 2.12.51.56.82 1.27.82 2.15 0 3.07-1.87 3.75-3.65 3.95.29.25.54.73.54 1.48 0 1.07-.01 1.93-.01 2.2 0 .21.15.46.55.38A8.01 8.01 0 0 0 16 8c0-4.42-3.58-8-8-8z"/></svg>
          GitHub</a>${switcher}
      </nav>
      <div class="flex items-center gap-2 md:hidden">
        ${switcher}
        <button id="menu-btn" class="p-2 rounded-lg hover:bg-lecce-100 text-stone-800" aria-label="Menu" aria-expanded="false">
          <svg class="h-6 w-6" fill="none" stroke="currentColor" stroke-width="2" viewBox="0 0 24 24"><path stroke-linecap="round" d="M4 7h16M4 12h16M4 17h16"/></svg>
        </button>
      </div>
    </div>
    <div id="mobile-nav" class="hidden md:hidden border-t border-lecce-200 bg-[#fdf9f0] px-4 py-3 flex flex-col gap-1">${nav}
      <a href="${REPO}" class="mt-1 px-3 py-2 rounded-lg text-sm font-semibold bg-[#1d1612] text-[#fdf9f0] text-center">GitHub</a>
    </div>
  </header>`;

  const footer = `
  <footer class="border-t border-lecce-200 bg-gradient-to-b from-lecce-100/70 to-lecce-100 mt-24">
    <div class="max-w-6xl mx-auto px-4 py-12 grid gap-10 md:grid-cols-3 text-sm text-stone-600">
      <div>
        <div class="flex items-center gap-2.5 font-extrabold text-stone-900 text-base">
          <img src="${A}assets/logo.svg" alt="" class="h-7 w-7 rounded-md"> rustico
        </div>
        <p class="mt-3 leading-relaxed">${T.tag}</p>
      </div>
      <div>
        <div class="font-bold text-stone-900 mb-3">${T.site}</div>
        <ul class="space-y-2">
          <li><a class="hover:text-rust-600 transition-colors" href="install.html">${T.nav[0][1]}</a></li>
          <li><a class="hover:text-rust-600 transition-colors" href="docs.html">${T.nav[1][1]}</a></li>
          <li><a class="hover:text-rust-600 transition-colors" href="examples.html">${T.ex}</a></li>
          <li><a class="hover:text-rust-600 transition-colors" href="tutorial-nvidia.html">${T.nav[3][1]}</a></li>
          <li><a class="hover:text-rust-600 transition-colors" href="tutorial-b60.html">${T.nav[4][1]}</a></li>
        </ul>
      </div>
      <div>
        <div class="font-bold text-stone-900 mb-3">${T.project}</div>
        <ul class="space-y-2">
          <li><a class="hover:text-rust-600 transition-colors" href="${REPO}">${T.code}</a></li>
          <li><a class="hover:text-rust-600 transition-colors" href="${REPO}/tree/develop/docs/bench">${T.bench}</a></li>
          <li><a class="hover:text-rust-600 transition-colors" href="${REPO}/issues">${T.issues}</a></li>
          <li><a class="hover:text-rust-600 transition-colors" href="${REPO}/blob/main/CHANGELOG.md">${T.changelog}</a></li>
          <li><a class="hover:text-rust-600 transition-colors" href="https://www.apache.org/licenses/LICENSE-2.0">${T.license}</a></li>
        </ul>
      </div>
    </div>
    <div class="border-t border-lecce-200/80 py-5 text-center text-xs text-stone-500">
      © 2026 <a class="hover:text-rust-600 underline" href="${OWNER_URL}">Emanuele Paiano</a> · ${T.legal}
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
    b.className = "copy-btn";
    b.type = "button";
    b.textContent = T.copy;
    b.addEventListener("click", async () => {
      const clone = pre.cloneNode(true);
      clone.querySelector(".copy-btn")?.remove();
      try {
        await navigator.clipboard.writeText(clone.innerText.trim());
        b.textContent = T.copied;
      } catch {
        b.textContent = T.err;
      }
      setTimeout(() => (b.textContent = T.copy), 1500);
    });
    pre.appendChild(b);
  });

  // Tab generici (data-tabs) e tab scuri hero (data-hero-tabs).
  document.querySelectorAll("[data-tabs]").forEach((box) => {
    const btns = box.querySelectorAll(".tab-btn");
    const panels = box.querySelectorAll(".tab-panel");
    const show = (id) => {
      btns.forEach((b) => b.setAttribute("aria-selected", b.dataset.target === id));
      panels.forEach((p) => (p.hidden = p.id !== id));
    };
    btns.forEach((b) =>
      b.addEventListener("click", () => {
        show(b.dataset.target);
        history.replaceState(null, "", "#" + b.dataset.target);
      })
    );
    const fromHash = location.hash.slice(1);
    show([...panels].some((p) => p.id === fromHash) ? fromHash : btns[0].dataset.target);
  });

  document.querySelectorAll("[data-hero-tabs]").forEach((box) => {
    const btns = box.querySelectorAll(".hero-tab");
    const panels = box.querySelectorAll(".hero-panel");
    const show = (id) => {
      btns.forEach((b) => b.setAttribute("aria-selected", b.dataset.target === id));
      panels.forEach((p) => (p.hidden = p.id !== id));
    };
    btns.forEach((b) => b.addEventListener("click", () => show(b.dataset.target)));
    if (btns.length) show(btns[0].dataset.target);
  });

  // Indice laterale con evidenziazione della sezione corrente.
  const toc = document.querySelector(".toc");
  if (toc && "IntersectionObserver" in window) {
    const map = new Map([...toc.querySelectorAll("a")].map((a) => [a.getAttribute("href").slice(1), a]));
    const io = new IntersectionObserver(
      (es) => {
        es.forEach((e) => {
          if (e.isIntersecting) {
            map.forEach((a) => a.classList.remove("active"));
            map.get(e.target.id)?.classList.add("active");
          }
        });
      },
      { rootMargin: "-80px 0px -70% 0px" }
    );
    map.forEach((_, id) => {
      const el = document.getElementById(id);
      if (el) io.observe(el);
    });
  }
})();
