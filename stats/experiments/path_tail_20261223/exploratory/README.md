# Exploratory path-tail scripts

Scratch-quality scripts behind `stats/next_method_ideas.md`. They do not follow
the repository's code style and are kept only so the numbers can be rerun.

| Script | What it measures | Output in `results/` |
|---|---|---|
| `suite_coverage.py` | Coverage on the main suite's families, common and local (`HS=1`) levels | `suite_common_level.txt`, `suite_local_level.txt` |
| `local_level.py`, `local_level_search.py`, `local_level_area.py` | Critical scores, worst staircases and areas on the local scale | `local_level_area.txt` |
| `region_exact.py`, `region_band.py`, `region_area.py` | Exact local certificate for rounded class regions, the band, and its area against M3 | `region_exact_*.txt`, `region_area.txt` |
| `region_chain_mc.py` | Monte Carlo certificate with look-back | `region_chain_mc_50.txt` |
| `certified_area.py` | Area of the path-tail band at certified levels against M3 | `certified_area.txt` |
| `limits.py` | Limits of product-type certificates; whether smooth data exclude staircases | `limits.txt` |
