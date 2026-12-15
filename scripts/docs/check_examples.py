#!/usr/bin/env python3
"""Parse README and manual command examples without importing the simulator."""

from __future__ import annotations

import re
import shlex

from build_site import MANUAL, ROOT, load_launch_module


def main() -> None:
    launch = load_launch_module()
    train = launch.build_train_parser()
    launch.add_camera_arg(train)
    parsers = {"scripts/train.py": train, "scripts/play.py": launch.build_play_parser()}
    count = 0
    for path in [ROOT / "README.md", *sorted(MANUAL.glob("*.md"))]:
        for block in re.findall(r"```bash\n(.*?)\n```", path.read_text(), flags=re.S):
            for line in block.replace("\\\n", " ").splitlines():
                tokens = shlex.split(line, comments=True)
                if not tokens or tokens[0] not in {"python", "torchrun"}:
                    continue
                script = next((token for token in tokens if token in parsers), None)
                if script is None:
                    continue
                args, extra = parsers[script].parse_known_args(tokens[tokens.index(script) + 1 :])
                unknown = [token for token in extra if "=" not in token or token.startswith("-")]
                if unknown:
                    raise ValueError(f"Unknown CLI arguments in {path.name}: {unknown}")
                if not args.task:
                    raise ValueError(f"Missing task in {path.name}: {line}")
                if script == "scripts/play.py" and not args.checkpoint:
                    raise ValueError(f"Missing playback checkpoint in {path.name}")
                if (
                    script == "scripts/train.py"
                    and args.algorithm == "dagger"
                    and not args.teacher_ckpt
                ):
                    raise ValueError(f"Missing DAgger teacher in {path.name}")
                if any(token.startswith("num_updates=") for token in extra):
                    raise ValueError(
                        f"Training budget must use algo_cfg.num_updates in {path.name}"
                    )
                count += 1
    print(f"Parsed {count} documented train/play commands; no simulator or training was started")


if __name__ == "__main__":
    main()
