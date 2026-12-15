"""Documentation release checks run with stdlib only, without the RL runtime."""

from __future__ import annotations

import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts/docs"))

from build_site import (
    MANUAL,
    cli_help,
    repository_provider,
    repository_url,
    rewrite_links,
    site_config,
    site_urls,
    source_url,
    verify_media,
)
from check_links import check_links

CONFIG = site_config()
REPOSITORY_URL = CONFIG["repository"]["url"]
COMPANION_VARIABLES = [site["env"] for site in CONFIG["sites"].values()]


class DocumentationBuildTests(unittest.TestCase):
    def setUp(self) -> None:
        self.enterContext(patch.dict(os.environ))
        for variable in ["DOCS_REPOSITORY_URL", "DOCS_REPOSITORY_PROVIDER", *COMPANION_VARIABLES]:
            os.environ.pop(variable, None)

    def test_source_links_follow_this_repositories_revision(self) -> None:
        content = "[contract](../../src/dex_rl/core/buffer.py) [next](quickstart.md)"
        actual = rewrite_links(content, MANUAL / "index.md", "release/test")
        self.assertIn(f"{REPOSITORY_URL}/blob/release%2Ftest/src/dex_rl/core/buffer.py", actual)
        self.assertIn("[next](quickstart.md)", actual)

    def test_github_source_links_keep_revision_query_and_anchor(self) -> None:
        with patch.dict(
            os.environ,
            {
                "DOCS_REPOSITORY_URL": "https://github.com/example/dexrl/",
                "DOCS_REPOSITORY_PROVIDER": "github",
            },
        ):
            actual = rewrite_links(
                "[source](../../src/dex_rl/core/buffer.py?plain=1#L12) [local](quickstart.md)",
                MANUAL / "index.md",
                "release/v1",
            )
            self.assertIn(
                "https://github.com/example/dexrl/blob/release%2Fv1/src/dex_rl/core/buffer.py?plain=1#L12",
                actual,
            )
            self.assertIn("[local](quickstart.md)", actual)
            self.assertEqual(repository_provider(), "github")
            self.assertEqual(repository_url(), "https://github.com/example/dexrl")

    def test_repository_routes_support_subpaths_and_reject_invalid_settings(self) -> None:
        self.assertEqual(repository_url(), REPOSITORY_URL)
        self.assertEqual(repository_provider(), "github")
        with patch.dict(os.environ, {"DOCS_REPOSITORY_URL": "https://source.example/team/dexrl/"}):
            self.assertEqual(
                source_url("docs/a file.md", "v1"),
                "https://source.example/team/dexrl/blob/v1/docs/a%20file.md",
            )
        for invalid in (
            "/relative",
            "file:///tmp/repo",
            "https://source.example/repo?q=1",
            "https://source.example/repo#readme",
        ):
            with (
                self.subTest(url=invalid),
                patch.dict(os.environ, {"DOCS_REPOSITORY_URL": invalid}),
            ):
                with self.assertRaisesRegex(ValueError, "DOCS_REPOSITORY_URL"):
                    repository_url()
        with patch.dict(os.environ, {"DOCS_REPOSITORY_PROVIDER": "other"}):
            with self.assertRaisesRegex(ValueError, "DOCS_REPOSITORY_PROVIDER"):
                repository_provider()

    def test_github_cta_changes_in_html_but_code_samples_remain_literal(self) -> None:
        cta = f'<a href="{REPOSITORY_URL}">Explore the source</a>'
        content = f"```{{raw}} html\n{cta}\n```\n```html\n{cta}\n```\n```{{code-block}} html\n{cta}\n```\n"
        with patch.dict(
            os.environ,
            {
                "DOCS_REPOSITORY_URL": "https://github.com/example/dexrl",
                "DOCS_REPOSITORY_PROVIDER": "github",
            },
        ):
            actual = rewrite_links(content, MANUAL / "index.md", "v1")
        self.assertIn('```{raw} html\n<a href="https://github.com/example/dexrl">', actual)
        self.assertIn(f"```html\n{cta}\n```", actual)
        self.assertIn(f"```{{code-block}} html\n{cta}\n```", actual)

    def test_repository_markdown_links_preserve_suffixes_and_literal_code(self) -> None:
        plain = f"[repository]({REPOSITORY_URL})"
        suffixed = f"[files]({REPOSITORY_URL}/?view=files#readme)"
        content = f"{plain}\n{suffixed}\n```markdown\n{plain}\n```\n"
        with patch.dict(os.environ, {"DOCS_REPOSITORY_URL": "https://github.com/example/dexrl"}):
            actual = rewrite_links(content, MANUAL / "index.md", "v1")
        self.assertIn("[repository](https://github.com/example/dexrl)", actual)
        self.assertIn("[files](https://github.com/example/dexrl/?view=files#readme)", actual)
        self.assertIn(f"```markdown\n{plain}\n```", actual)

    def test_missing_source_link_fails_before_release(self) -> None:
        with self.assertRaisesRegex(ValueError, "Missing repository link"):
            rewrite_links("[missing](../../src/dex_rl/removed.py)", MANUAL / "index.md", "test")

    def test_companion_base_url_supports_subpath_deployment(self) -> None:
        with patch.dict(
            os.environ,
            {
                "DEX_DOCS_URL": "https://docs.example/team/dex",
                "DEX_SCALE_DOCS_URL": "https://docs.example/team/scale",
            },
        ):
            self.assertEqual(site_urls()["dex"], "https://docs.example/team/dex/")
            self.assertEqual(site_urls()["dex-scale"], "https://docs.example/team/scale/")
            with patch.dict(os.environ, {"DEX_SCALE_DOCS_URL": "/relative/"}):
                with self.assertRaisesRegex(ValueError, "DEX_SCALE_DOCS_URL"):
                    site_urls()

    def test_every_build_requires_every_companion_website(self) -> None:
        for missing in COMPANION_VARIABLES:
            others = {name: "https://docs.example/site/" for name in COMPANION_VARIABLES}
            del others[missing]
            with (
                self.subTest(missing=missing),
                patch.dict(os.environ, others),
            ):
                with self.assertRaisesRegex(ValueError, missing):
                    site_urls()

    def test_code_is_literal_and_links_after_directives_are_rewritten(self) -> None:
        text = "```bash\n[example](../../not-a-file)\n```\n```{note}\nNote.\n```\n[code](../../setup.py)"
        actual = rewrite_links(text, MANUAL / "index.md", "test")
        self.assertIn("[example](../../not-a-file)", actual)
        self.assertIn(f"{REPOSITORY_URL}/blob/test/setup.py", actual)

    def test_parser_reference_comes_from_current_source(self) -> None:
        loaded_before = set(sys.modules)
        help_text = cli_help()
        self.assertIn("--resume_own_wandb_run", help_text["train-help.txt"])
        self.assertIn("--max_steps", help_text["play-help.txt"])
        self.assertNotIn("torch", set(sys.modules) - loaded_before)
        self.assertNotIn("dex_rl", set(sys.modules) - loaded_before)

    def test_media_is_hydrated_and_matches_provenance(self) -> None:
        verify_media()

    def test_link_checker_accepts_relative_subpaths_and_rejects_broken_anchors(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            site = Path(directory)
            (site / "guide").mkdir()
            (site / "index.html").write_text('<a href="guide/#install">Guide</a>')
            guide = site / "guide/index.html"
            guide.write_text('<h1 id="install">Install</h1><a href="../">Home</a>')
            self.assertEqual(check_links(site), 2)
            guide.write_text('<h1 id="renamed">Install</h1>')
            with self.assertRaisesRegex(ValueError, "missing anchor"):
                check_links(site)


if __name__ == "__main__":
    unittest.main()
