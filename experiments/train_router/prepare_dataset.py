"""Make a deterministic 80/20 split of one labeled JSONL dataset."""
import argparse
import json
import random
from collections import defaultdict
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path)
    parser.add_argument("output", type=Path, help="New dataset directory")
    args = parser.parse_args()
    groups = defaultdict(list)
    ids = set()
    with args.input.open() as stream:
        for line in stream:
            if not line.strip():
                continue
            row = json.loads(line)
            key = row["bench"], row["instance_id"]
            if key in ids or not row["instruction"].strip() or type(row["label"]) is not bool:
                raise ValueError(f"Invalid or duplicate task: {key}")
            ids.add(key)
            groups[row["bench"], row["label"]].append(row)
    splits = {"train": [], "val": []}
    for (bench, label), rows in sorted(groups.items()):
        rows.sort(key=lambda row: row["instance_id"])
        random.Random(f"42:{bench}:{label}").shuffle(rows)
        cut = round(0.8 * len(rows))
        splits["train"].extend(rows[:cut])
        splits["val"].extend(rows[cut:])
    if not all(splits.values()):
        raise ValueError("Insufficient examples for two nonempty splits")
    args.output.mkdir(parents=True, exist_ok=False)
    for split, rows in splits.items():
        dest = args.output / split
        dest.mkdir()
        with (dest / "tasks.jsonl").open("w") as stream:
            for row in rows:
                stream.write(json.dumps(row, ensure_ascii=False) + "\n")


if __name__ == "__main__":
    main()
