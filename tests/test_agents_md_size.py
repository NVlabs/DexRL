"""Keep the root guide small enough for agent and review guidance budgets."""

from pathlib import Path

# AGENTS.md loads whole into every agent and reviewer context, and agent file reads may
# stop near 32 KB; under this budget the guide reaches them whole, its last section included.
AGENTS_MD_BUDGET_BYTES = 30_000


def test_agents_md_fits_guidance_budget() -> None:
    guide = Path(__file__).resolve().parents[1] / "AGENTS.md"
    size = len(guide.read_bytes())
    assert size <= AGENTS_MD_BUDGET_BYTES, (
        f"AGENTS.md is {size:,} bytes (budget {AGENTS_MD_BUDGET_BYTES:,}). Move design detail "
        "into the docs/design_record.md entries and keep the Design rules projection complete."
    )
