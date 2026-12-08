"""Which checkpoint of the 100% run to score (runbook section 4 rule), so nobody does it by hand.

  python -m performance_eval.term_sft.pick_checkpoint --selection <95% dir>/selection.json --run <100% dir>

The 95% run's selection.json gives best.epoch_fraction; in the 100% run, take the checkpoint whose
step / total-steps is nearest to it (total = the last checkpoint's step; an extra final checkpoint 1-2 steps after
the 2.0-epoch one counts as the same point). Prints the checkpoint directory.
"""

import argparse
import json
from pathlib import Path

from performance_eval.term_sft.train_lora import CFG


def pick(steps: list[int], epoch_fraction: float) -> int:
    """epoch_fraction is in epochs (recall.csv: 0.5, 1.0, 1.5, 2.0); ties go to the earlier step."""
    total = max(steps)
    return min(steps, key=lambda s: (abs(CFG["epochs"] * s / total - epoch_fraction), s))


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--selection", type=Path, required=True)
    ap.add_argument("--run", type=Path, required=True)
    args = ap.parse_args(argv)
    fraction = json.loads(args.selection.read_text())["best"]["epoch_fraction"]
    steps = [int(p.name.split("-")[1]) for p in args.run.glob("checkpoint-*")]
    if not steps:
        raise SystemExit(f"no checkpoint-* in {args.run}")
    print(args.run / f"checkpoint-{pick(steps, fraction)}")


if __name__ == "__main__":
    main()
