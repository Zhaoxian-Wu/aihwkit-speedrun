# AIHWKit Speedrun project website

[Live project page](https://zhaoxian-wu.github.io/aihwkit-speedrun/)

Build and preview the site from the repository root with Python 3.9 or newer.
The build uses only the standard library. See [requirements.txt](../requirements.txt).

```sh
python3 website/build.py
python3 -m http.server 8000 --bind 127.0.0.1 --directory website/dist
```

Open [localhost:8000](http://localhost:8000). GitHub Pages serves the generated
site from the root of the `gh-pages` branch.

The build bundles the
[frozen SAMP CSV](../leaderboard/samp-tiny-b300/evidence/figure-20261120/throughput-progress-data.csv)
and derives the interactive chart values from it. Run the build again after
changing the page or its source data.

The masthead, sticky contents, typography, hero buttons, and results strip
are adapted from the
[Scalable Analog Training website branch](https://github.com/Zhaoxian-Wu/scalable-analog-training/tree/043e05ee3f6828011d5f012743563958071c4b3e/website).
