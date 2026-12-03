# Current Reproducibility Data and Workflow

Run all commands below from the repository root. Python 3.11 and the exact
versions in `revision/requirements.lock.txt` were used for the supplied results.

## Regenerate Tables and Figures Without New Experiments

```powershell
python -m pip install -r revision/requirements.lock.txt
python revision/code/validate_release_data.py
python revision/code/analyze_revision.py
python revision/code/supplement_analyses.py
python revision/code/excess_matched_analysis.py
python revision/code/completion_analysis.py
```

Inputs are read from `revision/original/` and `revision/data/`. Tables and figures
are written to `revision/derived/`. Analysis overwrites derived outputs, not raw
observations. Figure PDFs and optional table-formatting fragments are generated
locally and are not included in this repository or release archive.

## Supplied Observations

| File under `data/` | Rows | Unit |
|---|---:|---|
| `scheduler.csv` | 4,608 | Graph, coloring, activation-history, scheduler |
| `tail.csv` | 4,800 | Conditional activation history on one fixed graph/start |
| `matched_a.csv` | 768 | Degree-preserving paired-graph history |
| `matched_b.csv` | 1,152 | Fixed-n,m degree-sequence history |
| `algorithm.csv` | 1,440 | Search-method record; random coloring has no search |
| `exact.csv` | 26,676 | Configuration-scheduler case, not a simulated history |
| `simulator_checks.csv` | 24,000 | Short simulator-verification history |
| `completion_common.csv` | 1,152 | Own/common-ceiling times along the same history |
| `completion_survival.csv` | 12,000 | Small-instance direct/event history |
| `completion_runtime.csv` | 2,304 | Equal-allowance timing record |

The two original CSVs in `original/` each contain 9,600 rows. The current analysis
reads them as frozen inputs. Four-start and timed multistart records can contain
multiple searches, so record counts must not be called numbers of independent
search trajectories. Pilots and checkpoints are not duplicated in released data.

## Variables and Clocks

- `phi0`, `H`, `X0`, `W`, `epsilon`, `p_star`, `lambda_`: initial energy and
  certificate parameters; the original table uses longer diagnostic names.
- `tau_H`: attempted activations to the graph-specific rounded ceiling.
- `tau_NE`: attempted activations to no strict improving vertex; can exceed `tau_H`.
- `accepted`: number of strict recolorings; `attempts` includes rejected draws.
- `B_old`, `B_gain`, `B_combined`: degree-weighted, gain-sensitive, and minimum
  expectation certificates for the row's fixed activation distribution.
- `common_H`, `common_X0`, `tau_common`: shared absolute ceiling, shared initial
  excess, and its hitting time in the common-target experiment.
- `budget`, `elapsed`, `setup_seconds`, `overshoot_seconds`: timing allowance and
  measured costs. Initialization, maintaining the active set, and restarts are
  charged. Graph-generation and end-to-end costs are also reported separately.
- `censored`: explicit incomplete-run status where the simulation deadline applies.
- `incomplete_initialization`: a timed search reached its allowance during setup.

Improving-only mode counts accepted selections rather than attempted activations.
Event-driven mode samples geometric waits and conditional improving vertices;
it preserves the attempted-clock distribution, not identical pseudorandom paths
across implementations. All fixed-state probability guarantees condition on the
specified graph, initial coloring, and scheduler.

## Key Derived Tables

`certificate_summary.csv` and `original_summary.json` report mean certificates,
ratio conventions, and the 212 zero/zero cases. `controlled_slices.csv` fixes the
other dimensions at n=400, k=4, target degree 8 as appropriate. `WS_decomposition.csv`
and `similar_density.csv` retain palette and density conditions.

`completion_scheduler_certificates.csv` gives observed means, original/gain/combined
bounds, ratios of means, and graph-bootstrap intervals. `completion_tail_comparisons.csv`
contains like-for-like 90/95/99% quantiles, all time certificates, exceedances, and
pointwise one-sided exact binomial upper limits.

`completion_common_contrasts.csv`, `completion_common_means.csv`, and
`completion_covariate_balance.csv` distinguish own and common targets and report
remaining imbalance. Clustering has no common support between regular and
heterogeneous ensembles; regular-graph assortativity is undefined. Historical
`matched_b.csv` used numeric `0` for that undefined correlation; completion balance
tables leave it missing. No outcome-based graph selection or complete causal
isolation is claimed.

`completion_exact_survival.csv`, `completion_survival_curves.csv`, and
`completion_survival_discrepancies.csv` compare exact and empirical survival at
every prespecified integer time 0--100. Pointwise binomial intervals and per-stratum
uniform-in-time DKW bands are different from simultaneous guarantees across strata.

`completion_runtime_summary.csv` and `completion_runtime_contrasts.csv` average
timing repetitions and starts within graph before graph-level resampling. Timing
version 2 fixes history seeds across repeats and both allowances. These are frozen,
hardware-sensitive observations, not a promise of identical future wall times.

## Optional Fresh Verification

These commands execute new verification calculations or histories and may
overwrite their corresponding verification outputs. They are not needed to
regenerate the supplied statistical tables:

```powershell
python revision/code/revision_experiments.py exact
python revision/code/revision_experiments.py verify
python revision/code/independent_simulator_audit.py
python revision/code/verify_original.py
python revision/code/completion_experiments.py exact
python revision/code/completion_checks.py
```

Exact enumeration uses at most 3^5 states in the original finite-state check and
at most 2^6 in completion survival checks. Exact finite calculations validate
instances, not a universal theorem by exhaustive testing of all graphs.

## Optional Fresh Grids

The configuration is in `config/experiments.json`. To regenerate any grid,
use a fresh extracted directory and retain the released observations unchanged.
Each grid is piloted first; fixed task hashes allow checkpointed resumption.

```powershell
python revision/code/revision_experiments.py scheduler --pilot
python revision/code/revision_experiments.py scheduler
python revision/code/revision_experiments.py matched_a --pilot
python revision/code/revision_experiments.py matched_a
python revision/code/revision_experiments.py matched_b --pilot
python revision/code/revision_experiments.py matched_b
python revision/code/revision_experiments.py tail --pilot
python revision/code/revision_experiments.py tail
python revision/code/revision_experiments.py algorithm --pilot
python revision/code/revision_experiments.py algorithm
python revision/code/completion_experiments.py common --pilot
python revision/code/completion_experiments.py common
python revision/code/completion_experiments.py survival --pilot
python revision/code/completion_experiments.py survival
python revision/code/completion_experiments.py runtime --pilot
python revision/code/completion_experiments.py runtime
```

Run equal-budget timings after other study computations finish. They use one
worker; other grids use at most two with one BLAS/OpenMP thread per worker.

## Checksums and Platform Behavior

`SHA256SUMS.txt` covers the released payload except itself. Frozen current CSVs,
derived observations, and original snapshots use Git attributes that preserve
their bytes. The validator also recognizes Git's CRLF-to-LF conversion for text
files when checking a Windows checkout; it never normalizes numerical fields.
Generated outputs not in the release manifest are ignored, not silently added.
