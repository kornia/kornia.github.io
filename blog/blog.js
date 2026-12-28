// Client-side category filter, search on /blog/, and copy buttons on post code blocks.
(function () {
  "use strict";

  var tagsBox = document.getElementById("blog-tags");
  var search = document.getElementById("blog-search");
  var list = document.getElementById("blog-list");
  var empty = document.getElementById("blog-empty");

  if (list) {
    var items = Array.prototype.slice.call(list.querySelectorAll("[data-categories]"));
    var active = "all";

    function render() {
      var q = search ? search.value.trim().toLowerCase() : "";
      var shown = 0;
      items.forEach(function (item) {
        var cats = (item.dataset.categories || "").split(",").filter(Boolean);
        var hay = (item.dataset.search || "").toLowerCase();
        var ok = (active === "all" || cats.indexOf(active) !== -1) && (!q || hay.indexOf(q) !== -1);
        item.hidden = !ok;
        if (ok) shown++;
      });
      if (empty) empty.hidden = shown > 0;
    }

    if (tagsBox) {
      tagsBox.addEventListener("click", function (e) {
        var btn = e.target.closest(".news-tag");
        if (!btn) return;
        active = btn.dataset.tag || "all";
        tagsBox.querySelectorAll(".news-tag").forEach(function (b) {
          b.classList.toggle("is-active", b === btn);
          b.setAttribute("aria-pressed", b === btn ? "true" : "false");
        });
        render();
      });
    }

    if (search) search.addEventListener("input", render);
  }

  // Add copy buttons to fenced code blocks on article pages.
  var article = document.querySelector(".blog-article");
  if (article && navigator.clipboard) {
    article.querySelectorAll("pre").forEach(function (pre) {
      var code = pre.querySelector("code");
      if (!code) return;
      var btn = document.createElement("button");
      btn.type = "button";
      btn.className = "blog-code-copy";
      btn.textContent = "Copy";
      btn.addEventListener("click", function () {
        navigator.clipboard.writeText(code.textContent).then(function () {
          btn.textContent = "Copied";
          setTimeout(function () { btn.textContent = "Copy"; }, 1500);
        }).catch(function () {});
      });
      pre.appendChild(btn);
    });
  }
})();
