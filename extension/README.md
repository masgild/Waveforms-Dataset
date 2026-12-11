# Noise Coordinates and Exact Nearest-Neighbor Search on Waveform

I add residual coordinates in stages, then rotate each representation to see
how search work changes without changing any distances. I use the same Waveform
data and holdout split as in the main study.

- [Waveform noise and exact search paper](waveform-noise-and-exact-search-paper.pdf)
- [Waveform noise and exact search notebook](waveform-noise-and-exact-search-notebook.ipynb)
- Vector figures: [One waveform and its residual](figures/waveform-signal-and-residual.pdf), [Classification transitions](figures/classification-transitions.pdf), and [Per-query search work distributions](figures/query-work-distributions.pdf)
- [Reference run metrics](results/metrics.json) and [paired records for individual queries](results/queries.json)
- [LaTeX source](paper.tex) and [bibliography](references.bib)

To run the notebook, install the project and notebook dependencies in a Python
3.11 environment. Then run the following from the repository root.

```sh
python -m pip install -r requirements.txt pandas==2.3.3 ipykernel==7.3.0 nbconvert==7.17.1
python -m nbconvert --to notebook --execute --output-dir=build \
  extension/waveform-noise-and-exact-search-notebook.ipynb
```

The notebook reads the archived results by default. Set `RECOMPUTE = True` in
its first code cell to rerun all seven noise levels and six paths without
replacing the archive. To save a fresh set of metrics separately, run
`python -m extension.study`. Timings can vary across machines.

The LaTeX source is provided for reference. The PDF is the ready-to-read report.
