"""Generate synthetic input data for pipeline testing.

Creates data/processed/01_input.parquet with 500 rows of placeholder text.
No real dataset or network access required.
"""

import random
from pathlib import Path

import pandas as pd

TEXTS = [
    "The item arrived quickly and works as expected.",
    "Excellent build quality and great value for the money.",
    "Stopped working after two weeks of normal use.",
    "Instructions were unclear and assembly was frustrating.",
    "Fast delivery, well packaged, very happy with this purchase.",
    "Poor customer support when I tried to get a replacement.",
    "Average product — does the job but nothing special.",
    "Would recommend to anyone looking for a reliable option.",
    "Returned it immediately, not as described in the listing.",
    "Solid construction, has held up well after several months.",
]


def main(n: int = 500, seed: int = 42) -> None:
    random.seed(seed)
    rows = [
        {"index": i, "text": random.choice(TEXTS)}
        for i in range(n)
    ]
    df = pd.DataFrame(rows)

    out = Path("data/processed/01_input.parquet")
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(out, index=False)
    print(f"Wrote {n} rows → {out}")


if __name__ == "__main__":
    main()
