#!/usr/bin/env python3
"""Build DexRL's own manual without a simulator or another repository."""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import os
import re
import shlex
import shutil
import subprocess
import sys
import tomllib
from pathlib import Path
from types import ModuleType
from typing import Any
from urllib.parse import quote, urlsplit, urlunsplit

ROOT = Path(__file__).resolve().parents[2]
DOCS = ROOT / "docs"
MANUAL = DOCS / "manual"
STAGING = ROOT / ".docs-build"
SOURCE = STAGING / "source"
SITE_CONFIG = DOCS / "site.toml"
LINK = re.compile(r"(\]\()(<[^>]+>|[^\s)]+)(?=[\s)])")
HREF = re.compile(r"href=(?P<quote>[\"'])(?P<url>https?://[^\"']+)(?P=quote)")


def site_config() -> dict[str, Any]:
    """Read the repository and companion website configuration."""
    with SITE_CONFIG.open("rb") as file:
        return tomllib.load(file)


def http_base(value: str, name: str) -> str:
    """Validate an absolute HTTP(S) URL without query or fragment, without a trailing slash."""
    parsed = urlsplit(value)
    if (
        parsed.scheme not in {"http", "https"}
        or not parsed.netloc
        or parsed.query
        or parsed.fragment
    ):
        raise ValueError(f"{name} must be an absolute HTTP(S) URL without query or fragment")
    return value.rstrip("/")


def repository_relocated() -> bool:
    """Whether this build publishes source links for a repository other than the configured one."""
    return "DOCS_REPOSITORY_URL" in os.environ


def internal_repository_url() -> str:
    """The repository URL used by manual source links."""
    return http_base(site_config()["repository"]["url"], f"{SITE_CONFIG.name} repository.url")


def repository_url() -> str:
    """Resolve the repository that owns this build's source links."""
    if repository_relocated():
        return http_base(os.environ["DOCS_REPOSITORY_URL"], "DOCS_REPOSITORY_URL")
    return internal_repository_url()


def repository_provider() -> str:
    """Select the source-host route and Sphinx repository button."""
    value = os.environ.get("DOCS_REPOSITORY_PROVIDER", site_config()["repository"]["provider"])
    if value not in {"github", "gitlab"}:
        raise ValueError("DOCS_REPOSITORY_PROVIDER must be github or gitlab")
    return value


def source_url(path: str, ref: str) -> str:
    """Build a source-file URL for the configured repository and revision."""
    route = "blob" if repository_provider() == "github" else "-/blob"
    return f"{repository_url()}/{route}/{quote(ref, safe='')}/{quote(path)}"


def site_urls() -> dict[str, str]:
    """Resolve each companion website's base URL, ending in a slash.

    Raises:
        ValueError: A companion URL is missing or malformed.
    """
    result = {}
    for name, site in site_config()["sites"].items():
        variable = site["env"]
        if variable not in os.environ:
            raise ValueError(f"set {variable} to the published {name} website")
        result[name] = http_base(os.environ[variable], variable) + "/"
    return result


def relocate(url: str) -> str | None:
    """Map a repository link to this build's repository; None if not one."""
    parsed = urlsplit(url)
    root = urlunsplit((parsed.scheme, parsed.netloc, parsed.path.rstrip("/"), "", ""))
    if root == internal_repository_url():
        target = repository_url() + ("/" if parsed.path.endswith("/") else "")
        return urlunsplit(("", "", target, parsed.query, parsed.fragment))
    return None


def source_ref() -> str:
    """Bind repository source links to the revision being documented."""
    if "DOCS_SOURCE_REF" in os.environ:
        return os.environ["DOCS_SOURCE_REF"]
    return subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()


def load_launch_module() -> ModuleType:
    """Load the stdlib-only pre-launch parsers without importing dex_rl."""
    path = ROOT / "src/dex_rl/utils/launch.py"
    spec = importlib.util.spec_from_file_location("dexrl_docs_launch", path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Cannot load the CLI parser from {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def cli_help() -> dict[str, str]:
    """Generate reference text from the actual train/play parser definitions."""
    launch = load_launch_module()
    train = launch.build_train_parser()
    launch.add_camera_arg(train)
    play = launch.build_play_parser()
    result = {}
    for name, parser in (("train", train), ("play", play)):
        parser.prog = f"scripts/{name}.py"
        result[f"{name}-help.txt"] = parser.format_help()
    return result


def rewrite_links(markdown: str, source: Path, ref: str) -> str:
    """Keep manual links local and bind implementation links to this repository."""

    def rewrite(match: re.Match[str]) -> str:
        value = match[2]
        wrapped = value.startswith("<")
        value = value.removeprefix("<").removesuffix(">")
        relocated = relocate(value)
        if relocated is not None:
            resolved = relocated
        else:
            url = urlsplit(value)
            if url.scheme or url.netloc or not url.path or url.path.startswith("/"):
                return match[0]
            path = (source.parent / url.path).resolve()
            if path.is_relative_to(MANUAL):
                return match[0]
            if not path.is_relative_to(ROOT) or not path.exists():
                raise ValueError(f"Missing repository link in {source.relative_to(ROOT)}: {value}")
            target = source_url(path.relative_to(ROOT).as_posix(), ref)
            resolved = urlunsplit(("", "", target, url.query, url.fragment))
        if wrapped:
            resolved = f"<{resolved}>"
        return match[1] + resolved

    # Code samples remain literal; only documentation prose owns these links.
    output = []

    def rewrite_href(line: str) -> str:
        def replace(match: re.Match[str]) -> str:
            relocated = relocate(match["url"])
            if relocated is None:
                return match[0]
            return f"href={match['quote']}{relocated}{match['quote']}"

        return HREF.sub(replace, line)

    active_fence: tuple[str, str] | None = None
    for line in markdown.splitlines(keepends=True):
        fence = re.match(r"\s*(`{3,}|~{3,})(.*)", line)
        if active_fence:
            if active_fence[1] == "raw_html":
                output.append(rewrite_href(line))
            elif active_fence[1] == "code":
                output.append(line)
            else:
                output.append(rewrite_href(LINK.sub(rewrite, line)))
            if fence and fence[1] == active_fence[0] and not fence[2].strip():
                active_fence = None
            continue
        if fence:
            directive = fence[2].strip()
            if directive.startswith("{raw} html"):
                kind = "raw_html"
            elif not directive.startswith("{") or directive.startswith(("{raw}", "{code")):
                kind = "code"
            else:
                kind = "prose"
            active_fence = (fence[1], kind)
            output.append(line)
            continue
        output.append(rewrite_href(LINK.sub(rewrite, line)))
    return "".join(output)


def write_staged(path: Path, content: bytes) -> None:
    """Preserve unchanged timestamps for incremental preview builds."""
    if not path.exists() or path.read_bytes() != content:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(content)


def prepare_sources() -> None:
    """Stage only this repository's manual, figures and generated parser help."""
    verify_media()
    staged = set()
    ref = source_ref()
    for path in MANUAL.rglob("*"):
        if not path.is_file():
            continue
        content = path.read_bytes()
        if path.suffix == ".md":
            content = rewrite_links(content.decode(), path, ref).encode()
        target = SOURCE / path.relative_to(MANUAL)
        write_staged(target, content)
        staged.add(target)
    for name, help_text in cli_help().items():
        target = SOURCE / "generated" / name
        write_staged(target, help_text.encode())
        staged.add(target)
    for path in SOURCE.rglob("*"):
        if path.is_file() and path not in staged:
            path.unlink()


def verify_media() -> None:
    """Reject missing, unhydrated or altered copies of the recorded project media."""
    directory = DOCS / "assets/media"
    provenance = json.loads((directory / "provenance.json").read_text())
    for asset in provenance["assets"]:
        path = directory / asset["file"]
        content = path.read_bytes()
        if content.startswith(b"version https://git-lfs.github.com/spec/v1"):
            raise ValueError(f"{path} is a Git LFS pointer; run git lfs pull")
        if len(content) != asset["bytes"] or hashlib.sha256(content).hexdigest() != asset["sha256"]:
            raise ValueError(f"Media differs from its recorded provenance: {path}")


def main() -> None:
    """Use one strict Sphinx build for local development and Pages publishing."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("prepare", "build", "serve"))
    parser.add_argument("--port", type=int, default=8001)
    args = parser.parse_args()
    prepare_sources()
    if args.action == "prepare":
        return
    module = "sphinx_autobuild" if args.action == "serve" else "sphinx"
    command = [sys.executable, "-m", module, "-b", "dirhtml", "-c", str(DOCS), "-W"]
    command.extend(["-d", str(STAGING / "doctrees")])
    if args.action == "serve":
        command.extend(
            ["--host", "127.0.0.1", "--port", str(args.port), "--ignore", str(STAGING / "**")]
        )
        command.extend(
            ["--pre-build", shlex.join([sys.executable, str(Path(__file__).resolve()), "prepare"])]
        )
        for path in (DOCS, ROOT / "scripts/docs", ROOT / "src/dex_rl/utils/launch.py"):
            command.extend(["--watch", str(path)])
    else:
        if (ROOT / "site").exists():
            shutil.rmtree(ROOT / "site")
        command.extend(["-E", "-a", "--keep-going"])
    command.extend([str(SOURCE), str(ROOT / "site")])
    raise SystemExit(subprocess.call(command, cwd=ROOT))


if __name__ == "__main__":
    main()
