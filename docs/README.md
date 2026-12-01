# Kernel Atlas

This static site has two datasets. `data.json` preserves the 76 records in the original interactive survey snapshot. `updates.json` stores curated website additions, each with a stable ID, an arXiv v1 link and submission date, and summaries in Chinese and English. The survey search cutoff is October 10, 2026. Website additions include both more recent and earlier related work.

For a new entry, check the arXiv ID and title against both datasets. If a paper introduces both a benchmark and a method, give its record both roles. Add the original paper link and any first-party resource confirmed by the paper or authors. Set `postCutoff` by comparing the paper's recorded v1 submission date with the cutoff, and note earlier releases when they matter. Update the date at the top of `updates.json` and add the work to the repository's living README.

From the repository root, run `python -m http.server 8000 --bind 127.0.0.1 --directory docs` and open `http://127.0.0.1:8000/` to preview the site. To publish it through GitHub Pages in this repository, select the default branch and `/docs` as the source after merging the update. The existing `luckily268.github.io/kernel-atlas/` address is deployed from the separate `luckily268/kernel-atlas` repository. Its deployment is managed there.

The site layout and original dataset were adapted from the [public Kernel Atlas](https://github.com/luckily268/kernel-atlas/tree/5e257eb24aebb09fe1347e716b50d6e00483fe5c).
