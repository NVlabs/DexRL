/* Progressive enhancement: navigation, videos and images work without JavaScript. */
document.addEventListener("DOMContentLoaded", () => {
  const manualNav = document.querySelector(".bd-docs-nav > .bd-toc-item");
  if (manualNav) {
    const sections = [...manualNav.children]
      .filter(element => element.matches("p.caption") && element.nextElementSibling?.matches("ul"))
      .map(caption => {
        const links = caption.nextElementSibling;
        return {
          caption,
          links,
          current: Boolean(links.querySelector("li.current, a.current, a[aria-current='page'], a[aria-current='true']")),
        };
      });
    const hasCurrentSection = sections.some(section => section.current);
    for (const { caption, links, current } of sections) {
      const section = document.createElement("details");
      section.className = "dex-nav-section";
      section.classList.toggle("has-current-page", current);
      section.open = current || (!hasCurrentSection && caption.textContent.trim() === "Get started");
      const summary = document.createElement("summary");
      summary.className = "dex-nav-summary";
      summary.append(...caption.childNodes);
      caption.replaceWith(section);
      section.append(summary, links);
    }
  }

  const videos = document.querySelectorAll("video");
  for (const video of videos) {
    video.addEventListener("play", () => {
      for (const other of videos) {
        if (other !== video) other.pause();
      }
    });
  }
  document.addEventListener("visibilitychange", () => {
    if (document.hidden) videos.forEach(video => video.pause());
  });

  for (const figure of document.querySelectorAll("figure.dex-diagram, figure.dex-screenshot")) {
    const source = figure.querySelector("img");
    const button = document.createElement("button");
    button.className = "dex-expand";
    button.type = "button";
    const kind = figure.classList.contains("dex-diagram") ? "diagram" : "image";
    button.textContent = `Expand ${kind} ↗`;
    button.setAttribute("aria-label", `Expand ${kind}: ${source.alt}`);
    figure.append(button);
    button.addEventListener("click", () => {
      const dialog = document.createElement("dialog");
      dialog.className = "dex-image-dialog";
      dialog.setAttribute("aria-label", source.alt);
      const close = document.createElement("button");
      close.textContent = "Close ×";
      close.type = "button";
      close.addEventListener("click", () => dialog.close());
      const image = source.cloneNode();
      image.removeAttribute("width");
      image.removeAttribute("height");
      dialog.append(close, image);
      document.body.append(dialog);
      dialog.addEventListener("close", () => {
        dialog.remove();
        button.focus();
      });
      dialog.addEventListener("click", event => {
        if (event.target === dialog) dialog.close();
      });
      dialog.showModal();
    });
  }
});
