// Quick Revision — shared behaviour: sidebar TOC, search, theme, Q&A toggle, copy, python highlighting.
(function () {
  const PAGES = [
    ["01-python-backend-concurrency.html", "1. Python Backend & Concurrency"],
    ["02-agentic-ai-orchestration.html", "2. Agentic AI & Multi-Agent"],
    ["03-rag-data-pipelines.html", "3. RAG & Data Pipelines"],
    ["04-llm-internals-finetuning-inference.html", "4. LLM Internals, Fine-Tuning & Inference"],
    ["05-ai-integration-langchain.html", "5. AI Model Integration & LangChain"],
    ["06-llmops-cloud-observability-security.html", "6. LLMOps: Cloud, Observability & Security"],
    ["07-fullstack-integration-leadership.html", "7. Full-Stack Integration & Leadership"],
    ["08-cloud-scalability-resilience-monitoring.html", "8. Scalability, Resilience, Cost & Monitoring"],
    ["09-latest-advancements.html", "9. Latest Advancements & Staying Current"],
    ["10-gcp-rag-agent-architecture.html", "10. GCP RAG & Agent Architecture"],
    ["11-rag-agent-evaluation.html", "11. Evaluating RAG & Agents"],
    ["12-cache-invalidation-freshness.html", "12. Keeping RAG Answers Fresh"],
    ["13-python-fundamentals-core.html", "13. Python Fundamentals: Core, Internals & OOP"],
    ["14-python-data-ml-sql.html", "14. Python for Data & ML + SQL"],
  ];

  // ---- theme ----
  const saved = localStorage.getItem("qr-theme");
  if (saved) document.documentElement.dataset.theme = saved;
  else if (window.matchMedia("(prefers-color-scheme: dark)").matches) document.documentElement.dataset.theme = "dark";

  function slug(s) {
    return s.toLowerCase().replace(/[^a-z0-9]+/g, "-").replace(/(^-|-$)/g, "").slice(0, 60);
  }
  function esc(s) {
    return s.replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;");
  }

  // ---- python highlighting ----
  const KW = "False|None|True|and|as|assert|async|await|break|class|continue|def|del|elif|else|except|finally|for|from|global|if|import|in|is|lambda|nonlocal|not|or|pass|raise|return|try|while|with|yield|match|case|self";
  const PY = new RegExp(
    [
      "(#[^\\n]*)",                                                    // 1 comment
      "((?:[rRbBfFuU]{0,2})(?:\"\"\"[\\s\\S]*?\"\"\"|'''[\\s\\S]*?'''|\"(?:\\\\.|[^\"\\\\\\n])*\"|'(?:\\\\.|[^'\\\\\\n])*'))", // 2 string
      "(^[ \\t]*@[\\w.]+)",                                            // 3 decorator
      "\\b(" + KW + ")\\b",                                            // 4 keyword
      "\\b(\\d+(?:\\.\\d+)?(?:e[+-]?\\d+)?)\\b",                       // 5 number
    ].join("|"),
    "gm"
  );
  function highlightPython(code) {
    const src = code.textContent;
    let out = "", last = 0, m;
    PY.lastIndex = 0;
    while ((m = PY.exec(src))) {
      out += esc(src.slice(last, m.index));
      const cls = m[1] ? "tk-com" : m[2] ? "tk-str" : m[3] ? "tk-dec" : m[4] ? "tk-kw" : "tk-num";
      out += '<span class="' + cls + '">' + esc(m[0]) + "</span>";
      last = m.index + m[0].length;
      if (m[0].length === 0) PY.lastIndex++;
    }
    out += esc(src.slice(last));
    code.innerHTML = out;
  }

  // ---- glossary: hover tooltips + end-of-page list ----
  function applyGlossary(main, withSection) {
    const G = window.QR_GLOSSARY;
    if (!G) return;
    const keys = Object.keys(G).sort(function (a, b) { return b.length - a.length; });
    const alt = keys.map(function (k) { return k.replace(/[.*+?^${}()|[\]\\]/g, "\\$&"); }).join("|");
    const re = new RegExp("(?<![\\w.])(" + alt + ")(s?)(?!\\w)", "g");
    const SKIP = "pre, code, script, style, abbr, svg, .qr-glossary";
    const used = new Set();
    const walker = document.createTreeWalker(main, NodeFilter.SHOW_TEXT, {
      acceptNode: function (n) {
        if (!n.nodeValue.trim() || n.parentElement.closest(SKIP)) return NodeFilter.FILTER_REJECT;
        re.lastIndex = 0;
        return re.test(n.nodeValue) ? NodeFilter.FILTER_ACCEPT : NodeFilter.FILTER_REJECT;
      },
    });
    const nodes = [];
    while (walker.nextNode()) nodes.push(walker.currentNode);
    nodes.forEach(function (node) {
      const text = node.nodeValue, frag = document.createDocumentFragment();
      let last = 0, m;
      re.lastIndex = 0;
      while ((m = re.exec(text))) {
        frag.appendChild(document.createTextNode(text.slice(last, m.index)));
        const ab = document.createElement("abbr");
        ab.className = "gl";
        ab.dataset.term = m[1];
        ab.textContent = m[0];
        frag.appendChild(ab);
        used.add(m[1]);
        last = m.index + m[0].length;
      }
      frag.appendChild(document.createTextNode(text.slice(last)));
      node.parentNode.replaceChild(frag, node);
    });

    // single floating tooltip (works inside scrolling tables too)
    const tip = document.createElement("div");
    tip.id = "qr-tip";
    tip.setAttribute("role", "tooltip");
    document.body.appendChild(tip);
    function show(ab) {
      const e = G[ab.dataset.term];
      tip.innerHTML = "<b>" + esc(ab.dataset.term) + "</b> — " + esc(e[0]) + (e[1] ? '<span class="def">' + esc(e[1]) + "</span>" : "");
      tip.style.display = "block";
      const r = ab.getBoundingClientRect(), w = tip.offsetWidth, h = tip.offsetHeight;
      let left = Math.min(Math.max(8, r.left + r.width / 2 - w / 2), window.innerWidth - w - 8);
      let top = r.top - h - 8;
      if (top < 8) top = r.bottom + 8;
      tip.style.left = left + "px";
      tip.style.top = top + "px";
    }
    function hide() { tip.style.display = "none"; }
    main.addEventListener("mouseover", function (e) { const ab = e.target.closest("abbr.gl"); if (ab) show(ab); });
    main.addEventListener("mouseout", function (e) { if (e.target.closest("abbr.gl")) hide(); });
    main.addEventListener("click", function (e) { const ab = e.target.closest("abbr.gl"); if (ab) show(ab); else hide(); });
    window.addEventListener("scroll", hide, { passive: true });

    if (!withSection || !used.size) return;
    const terms = Array.from(used).sort(function (a, b) { return a.localeCompare(b, "en", { sensitivity: "base" }); });
    const sec = document.createElement("section");
    sec.className = "qr-glossary";
    let html = "<h2>Glossary: full forms &amp; definitions</h2>" +
      "<p>Every abbreviation used on this page (" + terms.length + " terms). Hover any dotted-underlined term in the text to see its full form.</p>" +
      '<div class="table-wrap"><table><thead><tr><th>Term</th><th>Full form</th><th>Definition</th></tr></thead><tbody>';
    terms.forEach(function (t) {
      html += "<tr><td><b>" + esc(t) + "</b></td><td>" + esc(G[t][0]) + "</td><td>" + esc(G[t][1] || "") + "</td></tr>";
    });
    sec.innerHTML = html + "</tbody></table></div>";
    main.appendChild(sec);
  }

  document.addEventListener("DOMContentLoaded", function () {
    const main = document.querySelector("main");
    const sidebar = document.querySelector(".sidebar");
    const here = location.pathname.split("/").pop() || "index.html";

    applyGlossary(main, !!sidebar);

    // ids for headings
    main.querySelectorAll("h2, h3").forEach(function (h) {
      if (!h.id) h.id = slug(h.textContent);
    });

    // ---- sidebar ----
    if (sidebar) {
      const pageTitle = document.body.dataset.title || document.title;
      let html = '<a class="home" href="index.html">&larr; Quick Revision</a>';
      html += '<div class="page-name">' + esc(pageTitle) + "</div>";
      html += '<input type="search" id="qr-search" placeholder="Filter this page…  ( / )">';
      html += '<ul class="toc">';
      main.querySelectorAll("h2, h3").forEach(function (h) {
        if (h.closest(".qa") || h.closest(".tldr") || h.closest(".card")) return;
        html += '<li class="lvl-' + h.tagName[1] + '"><a href="#' + h.id + '">' + esc(h.textContent) + "</a></li>";
      });
      html += "</ul>";
      html += '<div class="tools">' +
        '<button class="btn" id="qr-expand">Expand Q&amp;A</button>' +
        '<button class="btn" id="qr-collapse">Collapse</button>' +
        '<button class="btn" id="qr-theme">Theme</button></div>';
      sidebar.innerHTML = html;

      document.getElementById("qr-theme").onclick = function () {
        const t = document.documentElement.dataset.theme === "dark" ? "light" : "dark";
        document.documentElement.dataset.theme = t;
        localStorage.setItem("qr-theme", t);
      };
      document.getElementById("qr-expand").onclick = function () {
        main.querySelectorAll("details").forEach(function (d) { d.open = true; });
      };
      document.getElementById("qr-collapse").onclick = function () {
        main.querySelectorAll("details").forEach(function (d) { d.open = false; });
      };

      // active section highlight
      const links = {};
      sidebar.querySelectorAll(".toc a").forEach(function (a) { links[a.getAttribute("href").slice(1)] = a; });
      const obs = new IntersectionObserver(function (entries) {
        entries.forEach(function (e) {
          if (e.isIntersecting && links[e.target.id]) {
            Object.values(links).forEach(function (a) { a.classList.remove("active"); });
            links[e.target.id].classList.add("active");
          }
        });
      }, { rootMargin: "0px 0px -75% 0px" });
      main.querySelectorAll("h2, h3").forEach(function (h) { if (links[h.id]) obs.observe(h); });

      // search: filters <section> blocks and Q&A items by text
      const input = document.getElementById("qr-search");
      input.addEventListener("input", function () {
        const q = input.value.trim().toLowerCase();
        main.querySelectorAll("section, .qa").forEach(function (el) {
          el.classList.remove("hidden-by-search");
        });
        if (!q) return;
        main.querySelectorAll(".qa").forEach(function (el) {
          const hit = el.textContent.toLowerCase().includes(q);
          el.classList.toggle("hidden-by-search", !hit);
          if (hit) el.open = true;
        });
        main.querySelectorAll("section").forEach(function (el) {
          el.classList.toggle("hidden-by-search", !el.textContent.toLowerCase().includes(q));
        });
      });
      document.addEventListener("keydown", function (e) {
        if (e.key === "/" && document.activeElement !== input) { e.preventDefault(); input.focus(); }
        if (e.key === "Escape" && document.activeElement === input) { input.value = ""; input.dispatchEvent(new Event("input")); input.blur(); }
      });
    }

    // ---- code blocks ----
    main.querySelectorAll("pre > code").forEach(function (code) {
      if (code.classList.contains("language-python") || code.classList.contains("py")) highlightPython(code);
      const btn = document.createElement("button");
      btn.className = "copy";
      btn.textContent = "Copy";
      btn.onclick = function () {
        navigator.clipboard.writeText(code.textContent).then(function () {
          btn.textContent = "Copied";
          setTimeout(function () { btn.textContent = "Copy"; }, 1200);
        });
      };
      code.parentElement.appendChild(btn);
    });

    // ---- prev / next pager ----
    const idx = PAGES.findIndex(function (p) { return p[0] === here; });
    if (idx >= 0) {
      const pager = document.createElement("nav");
      pager.className = "pager";
      const prev = PAGES[idx - 1], next = PAGES[idx + 1];
      pager.innerHTML =
        (prev ? '<a href="' + prev[0] + '">&larr; ' + esc(prev[1]) + "</a>" : '<a href="index.html">&larr; All topics</a>') +
        (next ? '<a href="' + next[0] + '">' + esc(next[1]) + " &rarr;</a>" : '<a href="index.html">All topics &rarr;</a>');
      main.appendChild(pager);
    }
  });
})();
