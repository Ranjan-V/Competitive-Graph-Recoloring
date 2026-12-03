# Competitive Graph Recoloring

Reproducible simulation, exact verification, and statistical analysis of strict
best-response recoloring on finite, unweighted, undirected graphs.

The current release is **v2.0-scientific-reports-revision**. It contains code and
data only. It does not contain article sources, PDFs, correspondence, or
submission files, and does not indicate journal acceptance.

## Reproduce the Current Results

Use Python 3.11 and run these commands from the repository root:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r revision/requirements.lock.txt
python revision/code/validate_release_data.py
python revision/code/analyze_revision.py
python revision/code/supplement_analyses.py
python revision/code/excess_matched_analysis.py
python revision/code/completion_analysis.py
```

These analysis commands use the supplied observations; they do not rerun the
experiment grids. Generated figures and table-formatting outputs stay local and
are ignored by Git. The final analysis command generates the like-for-like
95% and 99% probability-certificate figure and the completion tables.

## Repository Structure

| Path | Contents |
|---|---|
| `code/` | Original installable simulator, earlier analysis, and unit tests |
| `code/outputs/data/` | Historical 9,600-run grid and relaxation replay |
| `revision/code/` | Current experiment, exact-check, analysis, and validation scripts |
| `revision/data/` | Fixed experimental observations and finite-state reference data |
| `revision/derived/` | Machine-readable summaries and supplementary tables |
| `revision/original/` | Frozen input CSVs and simulator snapshot used by current scripts |
| `revision/config/experiments.json` | Seed rules, study sizes, graph parameters, and clocks |
| `revision/README.md` | Data dictionary, statistical conventions, and detailed commands |
| `SHA256SUMS.txt` | Checksums of the released source/data/documentation payload |

The frozen engine under `revision/original/src/` intentionally isolates the
current reproduction workflow from later changes to the installable package.

## Scientific Scope

The conflict energy is the number of monochromatic edges. A strict best response
decreases this energy by the selected vertex's local gain. Accepted moves,
attempted activations, threshold attainment, and equilibrium absorption are
different quantities and are stored separately.

For the rounded degree ceiling `H`, write `X0 = max(Phi0 - H, 0)` and
`h(r) = sum(1/j, j=1..r)`. The uniform gain certificate is `n*h(X0)`; for a fixed
positive activation distribution it is `h(X0)/p_star`. This release compares
these certificates with the degree-weighted and combined bounds.

On the frozen 9,600 observations, mean original and gain certificates are
31,755.18024248 and 1,835.27733497 attempted activations. Their ratio is
17.30, a 94.22% reduction in the mean certificate. This is a ratio of mean
certificates, not a speedup of the recoloring dynamics. The bounds remain
conservative and concern conditional expectations rather than individual paths.

The data include exact finite-state checks, genuinely fixed-parameter slices,
degree-preserving and fixed-size/edge comparisons, a common-ceiling sensitivity,
four activation distributions, conditional probability bounds, exact versus
simulated survival, and equal-computational-allowance comparisons. Residual
clustering imbalance prevents causal attribution to degree variance alone.
No comparison with an implemented Tabucol or semidefinite solver is claimed.

## Tests and Optional Verification

```powershell
python -m unittest discover -s code/tests
python revision/code/validate_release_data.py
```

`validate_release_data.py` checks existing files without simulating new histories.
Fresh mathematical/simulator checks and full grids are available separately;
see `revision/README.md` before running them, because they can regenerate outputs.

## Determinism and Resources

Original master seed: `2026`. Current experiment seeds: `20261203` and
`20261204`, using the SHA256 descriptor rules in the scripts. Strict best-response
ties retain the current color; an accepted change uses the least indexed
minimizer. The supplied observations, seed rules, dependency lock, and bootstrap
conventions allow regeneration of the reported tables. CPU grids use at most two
workers; equal-budget timings use one. Wall-clock observations are
hardware-dependent and are not promised to reproduce bit for bit.

## Citation and Archival

See `CITATION.cff` for authors and version. The historical archive
[10.5281/zenodo.22118164](https://doi.org/10.5281/zenodo.22118164) is preserved.
It is not the DOI of this release. No new DOI is assumed; version-specific
archival metadata will be available after Zenodo processes the release.
The `.zenodo.json` metadata retains the historical archive's CC BY 4.0 license.
