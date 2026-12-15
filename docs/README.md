# Build and publish the DexRL manual

This repository owns the complete DexRL documentation website: source pages,
diagrams, media, theme, build/check commands and publishing pipeline. DexScale
builds its own manual independently. The two sites share visual conventions and
link to one another; neither imports the other's documentation or needs a sibling
checkout to build.

## Preview and check

Use Python 3.11 or newer. Documentation dependencies are
separate from the learning runtime. No simulator, CUDA, PyTorch installation or
training process is required.

```bash
python3 -m venv .venv-docs
.venv-docs/bin/python -m pip install -r docs/requirements.txt
git lfs pull --include="docs/assets/media/*.mp4"
export DEX_DOCS_URL="<published Dex documentation URL>"
export DEX_SCALE_DOCS_URL="<published DexScale documentation URL>"
make docs-check DOCS_PYTHON=.venv-docs/bin/python
make docs-serve DOCS_PYTHON=.venv-docs/bin/python
```

The preview opens at `http://127.0.0.1:8001/`; choose another port with
`DOCS_PORT=8002`. `make docs-build` produces the static `site/` directory.
`docs-check` validates routing/source links, parses documented train/play
commands with the actual pre-launch parser, checks media hashes, builds with
Sphinx warnings treated as errors and checks every local HTML link and anchor.
These checks do not execute training or validate a simulator environment.

## Author and maintain

Edit `docs/manual/`. Its index owns the navigation: Get started, Tutorials,
How-to guides, Concepts and Reference. Pages publish at the website root:
`/installation/`, `/quickstart/`, `/architecture/`, and so on. Keep ordinary
manual links relative so both the repository and website remain navigable.

Figures used by the manual live in `docs/manual/assets/`; the logo, CSS, scripts
and selected project recordings live in `docs/assets/`. Source links such as
`../../src/dex_rl/core/algorithm.py` are checked locally and rewritten to the
build's Git revision. Train/play help is generated from `utils/launch.py` during
the build. No copied CLI help or DexRL export needs a separate sync step.

Update the owning page alongside changes to public behavior, commands or config.
The design notes elsewhere in `docs/` retain their source/design scope and can be
linked without publishing working notes into the user manual.

## GitHub Pages for the public release

[The Pages workflow](../.github/workflows/docs-pages.yml) publishes this repository's
manual on `release: released`: when a **stable GitHub Release is published** or
a **prerelease is promoted to stable**. A maintainer can also run
**Actions → Publish documentation → Run workflow**. Drafts and prereleases do not
deploy through the release event. Manual dispatch publishes the selected ref,
including a development ref if the maintainer selects one.

The build checks out the release/ref and its Git LFS media, installs only the
documentation requirements, runs `make docs-check` and uploads `site/`. A separate
deployment job publishes the checked artifact; only that job has Pages write and
OIDC token permissions. Each deployment replaces the current site. This workflow
does not create a version archive.

Configure the released GitHub repository once:

1. Put this workflow on the default branch so manual dispatch is available; include
   it in the release commit as well.
2. In **Settings → Pages → Build and deployment**, select **GitHub Actions** as
   the source. The workflow reads the existing Pages configuration; it does not
   enable Pages on your behalf.
3. In **Settings → Secrets and variables → Actions → Variables**, set
   **`DEX_DOCS_URL`** and **`DEX_SCALE_DOCS_URL`** to the
   released Dex and DexScale documentation URLs. Every build requires both values.
4. Configure the **`github-pages`** environment's deployment branch/tag rules to
   permit the stable release tags and any branch used for manual publishing.
   A rule that permits only the default branch also blocks release-tag deployments.
   Retain any reviewer protections appropriate to the repository.
5. Ensure the new GitHub remote contains the Git LFS objects referenced by the
   release. Checkout hydrates them; media verification refuses pointer files or
   changed bytes.

Use the URL reported by the deployment job and **Settings → Pages**. An ordinary
project site has the form `https://OWNER.github.io/REPOSITORY/`; the workflow takes
its actual base URL from Pages, including a repository subpath or custom domain.
It derives source links and the repository button from the GitHub repository
running the workflow, with no hard-coded public owner or repository name.
Dex, DexRL and DexScale remain separate websites built and published by their own repos.

This configuration prepares publishing; it is not evidence that a public site is live.

## Hosting configuration

[`site.toml`](site.toml) holds the public source repository and the environment variable
for each companion website. Set those variables for local builds and publication.

| Variable | Purpose |
| --- | --- |
| `DOCS_SITE_URL` | Canonical URL for this site; optional for local preview |
| `DOCS_SOURCE_REF` | Git commit/ref for source links; local builds use `HEAD` |
| `DOCS_REPOSITORY_URL` | Repository root for source links and the repository button; `site.toml` otherwise |
| `DOCS_REPOSITORY_PROVIDER` | `gitlab` or `github`, selecting the source route and repository button; `site.toml` otherwise |
| `DEX_DOCS_URL`, `DEX_SCALE_DOCS_URL` | Required companion website base URLs |

The GitHub workflow sets `DOCS_REPOSITORY_URL`, `DOCS_REPOSITORY_PROVIDER`,
`DOCS_SOURCE_REF` and `DOCS_SITE_URL` from its checked-out repository and Pages
configuration, and the companion URLs from repository variables. These settings
also support testing a release build locally.

The Related documentation links below the manual navigation target the Dex site's
root and DexScale's `/dex-scale/` manual; crosslinks also use DexScale's `/overview/`
architecture routes. A trailing slash on a configured base is normalized, and
malformed URLs fail the build. Local validation checks that crosslinks are
constructed correctly, without claiming the other sites are live.

## Media provenance

The selected policy recordings are copied unchanged from the finalized project
website. `assets/media/provenance.json` records their source revisions,
descriptions, sizes and SHA-256 hashes, plus the derivation of the feet-box-lift
poster. The docs build checks those bytes and refuses Git LFS pointers. Playback
remains user initiated, with native controls and text descriptions. These project
demonstrations are separate from the Ant tutorial.
