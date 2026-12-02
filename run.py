"""Run repeated MovieLens replays and report seed sensitivity."""

import argparse
import json
from pathlib import Path
from statistics import mean

from replay import SOURCE, download, prepare, replay


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--seeds", type=int, default=5)
    parser.add_argument("--slate-size", type=int, default=4)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if not 1 <= args.seeds <= 20:
        parser.error("--seeds must be in 1..20")
    records, digest = download()
    runs = []
    for seed in range(args.seed, args.seed + args.seeds):
        train, stream = prepare(records, seed, args.slate_size)
        runs.append({"seed": seed, "contexts": len(stream), "results": replay(train, stream)})
    averages = {}
    for policy in runs[0]["results"]:
        rewards = [row["results"][policy]["mean_reward"] for row in runs]
        covered = [reward for reward in rewards if reward is not None]
        averages[policy] = mean(covered) if covered else None
    output = {
        "dataset_url": SOURCE,
        "dataset_sha256": digest,
        "slate_size": args.slate_size,
        "logging_policy": "synthetic uniform choice among held-out rated movies",
        "seed_average_matched_reward": averages,
        "runs": runs,
    }
    args.output.write_text(json.dumps(output, indent=2, allow_nan=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
