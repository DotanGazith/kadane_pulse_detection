# 04_publication — results

Publication outputs: the built paper and the aggregated final figures it references.

Expected here: `main.pdf` (built out-of-tree via `latexmk -pdf -outdir=../results main.tex` from
`../src/`) and the final figures collected from the study areas by `../src/assemble_figures.py`.
This folder is the manuscript's `\graphicspath` target.

Generated artifacts (`*.pdf`, `*.csv`, `*.png`, LaTeX aux files) are gitignored; this README is
tracked so the folder exists on clone. Regenerate via `make figures` then the `latexmk` build.
