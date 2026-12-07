/* The search bar: what it finds, the key that opens it, each result once, and the large copy of
   it on the landing page. The search itself is the theme's. */
(function () {
  "use strict";

  function open() {
    const toggle = document.getElementById("__search");
    const input = document.querySelector(".md-search__input");
    if (!input) return;
    if (toggle && !toggle.checked) toggle.click();
    input.focus();
  }

  function start() {
    const input = document.querySelector(".md-search__input");
    const form = document.querySelector(".md-search__form");
    const list = document.querySelector(".md-search-result__list");
    if (!input || !form || !list) return;
    input.placeholder = "Search the docs";
    input.setAttribute("aria-label", "Search the docs: pages, classes and functions");
    const key = document.createElement("kbd");
    key.className = "search-key";
    key.textContent = "/";
    key.title = "Press / to search";
    form.append(key);

    // A class whose name holds two of the words is found once for each: show it once.
    new MutationObserver(function () {
      const seen = new Set();
      for (const item of list.children) {
        const link = item.querySelector("a");
        if (!link) continue;
        const url = link.href.replace(/\?h=[^#]*/, "");
        item.hidden = seen.has(url);
        seen.add(url);
      }
    }).observe(list, { childList: true });

    document.addEventListener("keydown", function (event) {
      if ((event.ctrlKey || event.metaKey) && event.key.toLowerCase() === "k") {
        event.preventDefault();
        open();
      }
    });
    for (const button of document.querySelectorAll(".hero-search")) {
      button.addEventListener("click", open);
    }
  }

  if (document.readyState === "loading") document.addEventListener("DOMContentLoaded", start);
  else start();
})();
