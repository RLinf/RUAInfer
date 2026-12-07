(function () {
  "use strict";

  function init() {
    var match = window.location.pathname.match(/^(.*\/)(en|zh)\/(.*)$/);
    if (!match) return;

    var prefix = match[1];
    var page = match[3];
    var english = document.querySelector(".ruainfer-lang-en");
    var chinese = document.querySelector(".ruainfer-lang-zh");

    if (english) english.setAttribute("href", prefix + "en/" + page);
    if (chinese) chinese.setAttribute("href", prefix + "zh/" + page);
  }

  if (document.readyState === "loading") {
    document.addEventListener("DOMContentLoaded", init);
  } else {
    init();
  }
})();
