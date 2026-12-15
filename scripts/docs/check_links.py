#!/usr/bin/env python3
"""Check every local page, image, video, download and HTML anchor in the site."""

from __future__ import annotations

import argparse
from html.parser import HTMLParser
from pathlib import Path
from urllib.parse import unquote, urlsplit

from build_site import ROOT


class PageLinks(HTMLParser):
    def __init__(self) -> None:
        super().__init__()
        self.targets: list[str] = []
        self.anchors: set[str] = set()

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        for name, value in attrs:
            if value is None:
                continue
            if name == "id" or (tag == "a" and name == "name"):
                self.anchors.add(value)
            if name in {"href", "src", "poster"}:
                self.targets.append(value)


def check_links(site: Path) -> int:
    pages = {}
    for path in site.rglob("*.html"):
        if "_static" in path.relative_to(site).parts:
            # Theme distributions include unrendered Jinja macros as static files.
            continue
        parser = PageLinks()
        parser.feed(path.read_text())
        pages[path.resolve()] = parser
    if not pages:
        raise ValueError(f"No built HTML pages in {site}")
    errors = []
    for path, page in pages.items():
        for value in page.targets:
            url = urlsplit(value)
            if url.scheme or url.netloc:
                continue
            target = (path.parent / unquote(url.path)).resolve() if url.path else path
            if url.path.startswith("/"):
                errors.append(f"{path.relative_to(site)}: deployment-root-dependent URL {value}")
                continue
            if target.is_dir():
                target /= "index.html"
            if not target.is_file():
                errors.append(f"{path.relative_to(site)}: missing {value}")
            elif (
                url.fragment
                and target in pages
                and unquote(url.fragment) not in pages[target].anchors
            ):
                errors.append(f"{path.relative_to(site)}: missing anchor {value}")
    if errors:
        raise ValueError("\n".join(errors))
    return len(pages)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--site", type=Path, default=ROOT / "site")
    args = parser.parse_args()
    print(f"Checked local links and anchors across {check_links(args.site.resolve())} HTML pages")


if __name__ == "__main__":
    main()
