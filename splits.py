"""Train/validation/test split in which every writer appears in exactly one split."""

import random
from collections import defaultdict


def split_records(records, val_share=0.1, test_share=0.1, seed=42):
    """Return (train, val, test), about 80/10/10 by number of letters.

    Writers are grouped by name, so namesakes stay together. Unidentified writers
    and very prolific ones always go to train.
    """
    writers = defaultdict(list)
    for r in records:
        writers[" ".join(r.get("writer_name", "").split()).casefold()].append(r)

    targets = {"test": test_share * len(records), "val": val_share * len(records)}
    splits = {"train": [], "val": [], "test": []}
    names = sorted(writers)
    random.Random(seed).shuffle(names)
    for name in names:
        recs = writers[name]
        dest = "train"
        unknown = not name or name.startswith("óþekkt")
        # at most a quarter of a held-out split from one writer
        if not unknown:
            for split, target in targets.items():
                if len(recs) <= target / 4 and len(splits[split]) + len(recs) <= target:
                    dest = split
                    break
        splits[dest].extend(recs)

    return tuple(sorted(splits[s], key=lambda r: r["id"]) for s in ("train", "val", "test"))
