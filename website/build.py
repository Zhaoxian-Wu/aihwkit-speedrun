"""Build the static course-project site with the frozen SAMP evidence."""

import csv
import json
import shutil
from pathlib import Path


SITE_DIR = Path(__file__).resolve().parent
REPO_DIR = SITE_DIR.parent
EVIDENCE = (
    REPO_DIR / "leaderboard" / "samp-tiny-b300" / "evidence"
    / "figure-20261120" / "throughput-progress-data.csv"
)

# Display labels for the frozen observations. Numeric values come directly from the CSV.
STAGE_LABELS = {
    "109602": "Original SAMP baseline",
    "117979": "Embedding/head row reuse",
    "120788": "Bound-management retry reuse",
    "120888": "First-round bound-management preparation",
    "121291": "Cached bound-management row classification",
    "121426": "Fused negative log-likelihood",
    "123351": "Sparse row path",
    "129266": "Fused loss row statistics",
    "139569": "Autograd-thread row metadata",
    "149264": "Combined bound management and row-statistics loss",
    "159067": "Parallel final ADC",
    "159874": "ADC branch selection",
    "160123": "ADC random-number ownership partitions",
    "160979": "Event-based DAC buffer pool",
    "161128": "Eight-partition ADC",
    "162259": "Cached ADC mapping scalars",
    "162350": "Reused Gaussian-noise trigonometric results",
    "163694": "Ordered DAC compaction",
    "163926": "Warp-row DAC compaction",
    "164195": "Weight-load locality",
    "164452": "PTX ordered scan, confirmation",
    "164862": "CPU performance policy, first run",
    "164973": "CPU performance policy, second run",
    "169853": "First classifier replicate",
    "169878": "Prespecified confirmation",
}


def main():
    with EVIDENCE.open(encoding="utf-8", newline="") as source:
        observations = [
            {
                "job": row["job"],
                "label": STAGE_LABELS[row["job"]],
                "completed": row["completed_time"],
                "seconds": float(row["seconds_per_update"]),
                "samp": float(row["tokens_per_second"]),
                "record": float(row["running_max_tokens_per_second"]),
                "digital": float(row["digital_tokens_per_second"]),
            }
            for row in csv.DictReader(source)
        ]

    output = SITE_DIR / "dist"
    output.mkdir(exist_ok=True)
    # Remove the generated copy left by earlier site builds.
    (output / "AIHWKit_Course_Report.pdf").unlink(missing_ok=True)
    assets = [SITE_DIR / name for name in ("index.html", "styles.css", "app.js")]
    for asset in [*assets, EVIDENCE]:
        shutil.copyfile(asset, output / asset.name)
    data_script = "const throughputObservations = " + json.dumps(observations, indent=2) + ";\n"
    (output / "throughput-data.js").write_text(data_script, encoding="utf-8")
    print(f"Static site ready at {output}")


if __name__ == "__main__":
    main()
