# Path-tail levels for ROC curves with few inflection points

Supports section 3.5 of `stats/next_method_ideas.md`. `kernel.py` compiles
`kernel.c` with gcc on first import.

| Script | What it does | Output |
|---|---|---|
| `inflection_search.py` | Searches for the hardest curve with at most m inflections | `worst_by_inflection.jsonl` |
| `transfer.py` | Critical scores of all stored curves at another size | `results/transfer.txt` |
| `growth.py` | Coverage of the hardest stored curve at the diagonal's cutoff, by n | `results/growth.txt` |
| `curve_map.py` | Curve-by-curve coverage at the levels in `levels.json` | `results/curve_map.txt` |
| `suite_paired.py` | Paired coverage and area against the hybrid and M3 | `results/suite_paired.txt` |
| `spaced_corners.py` | Staircase worst case on both scales | `results/spaced_corners.txt` |
| `scale_area.py` | Area on the raw and local scales at two-inflection levels | `results/scale_area.txt` |

The searches scored curves on a 22-point mesh for speed. Everything under
`results/` uses a mesh that resolves half a count standard deviation, except
the model curves in `curve_map.txt`, which use the older 90-point mesh.
