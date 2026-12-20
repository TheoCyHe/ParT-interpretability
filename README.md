# ParT-interpretability

Code for the paper **"Physics interpretability of a Particle Transformer: To what extent do
sparse autoencoders capture observables used by a jet-tagging model?"** by Theodore He, Daniel Lu
and Josh Sugino, the final project for S&DS 3650 at Yale, Fall 2026.

We train a small Particle Transformer (ParT) to tell top-quark jets from ordinary (QCD) jets,
then train sparse autoencoders (SAEs) on its internal activations. We ask three things: whether
known jet observables (mass, N-subjettiness, energy correlators, …) are stored as dense
directions or as sparse SAE latents; whether the tagger's score uses them; and what the score
uses beyond them.

The version that goes with the course paper is the tag `sds365-final`.

## What is here, and what is not

Here: the library (`src/jetsae/`), the command-line scripts (`scripts/`), the configuration
files (`configs/`), the tests (`tests/`) and the pinned dependencies (`pyproject.toml`,
`uv.lock`).

Not here: the paper, the result tables and reports, trained checkpoints, SAE weights and job
logs. They are kept in the project's private working repository. This repository is a single
snapshot of the code, without the working repository's history.

Three things follow from that. Please read them before running anything.

1. **You can rerun the pipeline, but you will not get bit-identical files.** Training on a GPU
   is not exactly repeatable, so your tagger checkpoint and everything computed from it will
   differ slightly from ours.
2. **Some steps compare files with recorded checksums and stop if they differ.** The recorded
   sums belong to our checkpoints and to the "frozen" inputs of our held-out tests, which are
   not public. A rerun from scratch has to replace them first; the section
   [Rerunning from scratch](#rerunning-from-scratch-replace-the-recorded-checksums-first) says
   which ones and how.
3. **The split guard does nothing here.** In the project, `src/jetsae/guard.py` refused to load
   a held-out split until the git tag of that round of tests existed. This snapshot has no such
   tags, so the guard is switched off; its docstring explains what it did. Comments elsewhere
   that say a split "stays locked" describe the working repository.

Comments and docstrings also mention files that are not in this repository (`docs/…`,
`CLAUDE.md`, `results/…`). Those are the project's internal notes and outputs.

## Install

You need [uv](https://docs.astral.sh/uv/getting-started/installation/). It installs Python 3.13
and all packages at the versions pinned in `uv.lock`.

```bash
git clone https://github.com/TheoCyHe/ParT-interpretability.git
cd ParT-interpretability
uv sync --locked --extra cpu       # laptops: CPU PyTorch
# or, on a Linux machine with an NVIDIA GPU:
uv sync --locked --extra cu130     # PyTorch built for CUDA 13.0
uv run pytest                      # should pass (a few tests skip without data)
```

Always pass exactly one of `--extra cpu` or `--extra cu130`: a bare `uv sync` removes PyTorch.
Add `--extra physics` for FastJet and EnergyFlow, which the energy-flow-polynomial step and
some cross-check tests need.

Tell the code where data lives. The default is `./data` inside the clone, which git ignores.

```bash
export JETSAE_DATA=/path/to/data        # raw data, observables, checkpoints, SAE weights
export JETSAE_SCRATCH=/path/to/scratch  # large activation caches (default: $JETSAE_DATA/scratch)
```

## Data

The dataset is public: the top-tagging reference dataset (Kasieczka et al., SciPost Phys. 7, 014)
in the parquet format distributed with the Particle Transformer code. The download is 2.3 GiB
(2,464,307,200 bytes); with the extracted files it takes 4.6 GB.

```bash
mkdir -p "$JETSAE_DATA/raw" && cd "$JETSAE_DATA/raw"
curl -LO https://hqu.web.cern.ch/datasets/TopLandscape/TopLandscape.tar
md5sum TopLandscape.tar          # macOS: md5 TopLandscape.tar
                                 # PowerShell: Get-FileHash TopLandscape.tar -Algorithm MD5
# expected: 4fca2e47afbf321b0f201da6b804c404
tar -xf TopLandscape.tar         # gives TopLandscape/{train,val,test}_file.parquet
```

`uv run python scripts/get_data.py --config configs/data/toplandscape.yaml` does the same three
steps (download, md5 check, extract) and never overwrites an existing file.

The splits are row ranges of these files, defined in `configs/splits.yaml`. The dataset contains
exact duplicate jets; the ones we drop are listed in `configs/data/split_exclusions.csv`.

## Pipeline

Every script takes a configuration file and writes its outputs, with a copy of the configuration
and the code version, to its own run folder under `$JETSAE_DATA` or `results/`. Run scripts from
the repository root as `uv run python scripts/<name>.py …`. The steps below are in the order we
ran them. `scripts/slurm/` holds the job scripts we used on a SLURM cluster; each one shows the
exact command of its step.

| # | Step | Script | Config |
|---|---|---|---|
| 1 | Download and check the data; report the files and splits | `get_data.py`, `inspect_raw.py` | `configs/data/toplandscape.yaml`, `configs/splits.yaml` |
| 2 | List the duplicate jets to drop (already committed) | `make_exclusions.py` | `configs/splits.yaml` |
| 3 | Train the tagger (five seeds; seed 0 is analysed), evaluate it | `train_part.py`, `eval_part.py`, `summarize_part.py` | `configs/part/seed0.yaml` … `seed4.yaml` |
| 4 | Cache the tagger's activations at every site and verify the cache | `cache_acts.py`, `verify_cache.py` | `configs/acts/seed0.yaml` |
| 5 | Compute the 18 observables and the per-particle labels | `compute_observables.py` | `configs/observables/default.yaml` |
| 6 | Dense probe for jet mass at every site | `mass_probe.py` | `configs/probe/mass_seed0.yaml` |
| 7 | Train the sweep of 84 SAEs and report label-free measures | `train_saes.py`, `sweep_report.py` | `configs/sae/sweep_seed0.yaml` |
| 8 | Training-length study; extra SAE seeds, random dictionaries and other controls; reproducibility across SAE seeds | `length_study.py`, `train_controls.py`, `repro_check.py`, `repro_report.py` | `configs/sae/length_*.yaml`, `controls_*.yaml`, `repro_*.yaml` |
| 9 | Random-weight tagger: build it, cache its activations, train its SAEs | `make_random_part.py`, `cache_acts.py`, `random_part_seeds.py` | `configs/part/random_s0.yaml`, `configs/acts/random_s0*.yaml`, `configs/control/random_part_seeds.yaml` |
| 10 | Encode the chosen SAEs' sparse codes for the analysis splits | `export_codes.py` | `configs/export/freeze1a_seed0.yaml`, `random_s0*.yaml` |
| 11 | Exploration, one site at a time: single-latent and few-latent tests, particle labels, controls, report | `atlas_jets.py`, `atlas_tokens.py`, `atlas_control.py`, `cls_pca.py`, `atlas_report.py`, `atlas_d1_null.py` | `configs/atlas/full_L0.yaml` … `full_L4.yaml`, `random_L*.yaml` |
| 12 | Exploration extras: other bases, spans, latent groups | `discovery_baselines.py`, `subspaces.py`, `coverage.py`, `latent_structure.py` | the step-11 config plus `--extras configs/atlas/extras.yaml` |
| 13 | Positive control: plant known directions and recover them | `planted_control.py`, `planted_groups.py` | `configs/planted/L2_seed0.yaml`, `L2_seed0_pcspan.yaml` |
| 14 | Held-out tests, round 1 (representation) | `validate_claims.py --claims … --split validation` | `configs/validation/freeze2.yaml`; the step-11 scripts with `configs/atlas/validation/*.yaml` |
| 15 | Causal edits: pilot, fitted inputs, held-out round 2 | `rq3_pilot.py`, `rq3_freeze3_inputs.py`, `rq3_freeze3.py`, `rq3_freeze3_report.py` | `configs/rq3/pilot.yaml`, `freeze3_inputs.yaml`, `freeze3.yaml` |
| 16 | Surrogate on the 18 observables | `b1_residual_audit.py` | `configs/bottomup/b1.yaml` |
| 17 | Score-sensitive directions | `b2_active_subspace.py`, `b2_report.py` | `configs/bottomup/b2.yaml` |
| 18 | Latent attribution and switch-offs | `b4_attribution.py`, `b4_effects.py`, `b4_followups.py`, `b4_rotated.py`, `b4_report.py` | `configs/bottomup/b4.yaml` |
| 19 | Energy-flow polynomials; few-latent probes of the surrogate residual | `b3_efp.py`, `b3_report.py`, `b3_sae.py` | `configs/bottomup/b3.yaml`, `b3_sae.yaml` |
| 20 | Case studies of single latents; class-token geometry | `c1_exceptions.py`, `c3_class_token.py`, `c3_curve_link.py` | `configs/bottomup/c1.yaml`, `c3.yaml`, `c3_link.yaml` |
| 21 | Held-out tests, round 3 | `freeze2b_claims.py --claims … --split validation --part {b1,b2,b4,b4sub,combine}` | `configs/validation/freeze2b.yaml` |
| 22 | Held-out tests, round 4 | `freeze2c_claims.py --claims … --split validation --part {c1,b3s,c3,b3,combine}` | `configs/validation/freeze2c.yaml`, `freeze2c_c1.yaml` |
| 23 | Figures of the paper's supplement | `paper_figures.py` | needs a figure config and result tables that are not in this repository |

Steps 3, 4, 7 to 10, 13, 15, 17, 18 and 21 ran as GPU jobs; the others on CPUs. The frozen inputs
of rounds 3 and 4 are made by `freeze2b_claims.py --part inputs` and
`freeze2c_claims.py --part inputs_c3` / `inputs_b3` on the exploration split.

## Rerunning from scratch: replace the recorded checksums first

Several steps compare a file with a SHA-256 sum written in a config file and stop if the two
differ. The sums in this repository are those of **our** files. A rerun from scratch makes new
checkpoints and new inputs, with different sums, so each recorded sum has to be replaced before
the step that checks it. `sha256sum <file>` prints a file's sum (PowerShell:
`Get-FileHash <file> -Algorithm SHA256`).

**1. The tagger checkpoints: `configs/part/checkpoints.sha256`.** Loading a checkpoint whose
name is listed there with a different sum raises an error. After training (step 3, and step 9
for the random-weight tagger), and before caching activations (step 4):

```bash
cd "$JETSAE_DATA/runs/part"
sha256sum part_seed0/best.pt        # then put this sum on the part_seed0/best.pt line
```

Each line is `<sum>  <run>/<file>.pt`. You can also delete the lines: a checkpoint that is not
listed is accepted.

**2. The frozen inputs of the held-out tests.** These are files that the exploration steps
produced and that were fixed, with their sums, before each round of held-out tests: the fitted
surrogate models and their scores, the score-sensitive directions, the latent rankings and
groups, the edit statistics, and the class-token and energy-flow fits. **Our copies are not
public**: they stay in the project's private working repository. The claim files name them by
path (mostly under `results/…/job<ID>/`, some under `$JETSAE_DATA/bottomup/`) and by sum:

| Claim file | Where the frozen inputs are named |
|---|---|
| `configs/rq3/freeze3.yaml` (round 2) | `frozen_inputs:` (made by `rq3_freeze3_inputs.py`) and `inputs: configs/rq3/inputs.yaml` |
| `configs/validation/freeze2b.yaml` (round 3) | the `frozen:` section |
| `configs/validation/freeze2c.yaml` (round 4) | the `frozen:` section |

To rerun a round, first produce these files yourself with the earlier steps (11, 12 and 15 to
20, then `freeze2b_claims.py --part inputs` and `freeze2c_claims.py --part inputs_c3` /
`inputs_b3` on the `discovery` split). Then, in the claim file, set each entry's `file` to your
file and its `sha256` to your sum. A round that you rerun this way tests your frozen inputs, not
ours, so its numbers will differ somewhat from the paper's. Round 1
(`configs/validation/freeze2.yaml`) has no frozen files.

**3. Three smaller places of the same kind.**

- `configs/export/freeze1a_seed0.yaml` records the sums of the chosen SAEs' weights. Before
  step 10, put in the sums of your `weights.pt` files, or set `sha256: null` (the sum is then
  recorded but not checked).
- `configs/rq3/inputs.yaml` lists the run folders of step 12 (`jobs:`). Point them at your own
  run folders.
- `configs/bottomup/b2.yaml` (`frozen_inputs:`) and `configs/bottomup/b3.yaml`, `b3_sae.yaml`
  (`b1:`) name an input from an earlier step with its sum: the causal edits' fitted inputs and
  the surrogate's scores file. Put in your path and sum.

The sums of jet lists (`half_a_sha256` in the claim files, `HALF_A_SHA256` in
`src/jetsae/bottomup.py`) depend only on the dataset, the duplicate list and the seed. They
should match without any change; if one does not, your observables or split differ from ours.

## Running at small scale on a CPU

Most scripts take `--n-jets N`, which caps each split at N jets, so a step can be tried on a
laptop in minutes:

```bash
uv run python scripts/train_part.py --config configs/part/seed0.yaml --n-jets 5000
uv run python scripts/cache_acts.py --config configs/acts/seed0.yaml --n-jets 5000
uv run python scripts/compute_observables.py --config configs/observables/default.yaml --n-jets 5000
```

Small runs are for checking that the code works. Their numbers are not the paper's. Each
script's docstring lists its options; a few report-only scripts have no `--n-jets`.

## Hardware and software we used

- GPU steps: one university SLURM cluster, on NVIDIA RTX 5000 Ada and RTX PRO 6000 Blackwell
  cards, one GPU per job.
- Observable computation and the observable-based analyses: CPUs (cluster CPU nodes and
  laptops).
- Python 3.13, PyTorch 2.14, the versions in `uv.lock`; energy-flow polynomials from
  `energyflow`.

The job scripts in `scripts/slurm/` are written for that cluster (partition names, GPU type
names, a `module load uv` line). Adapt them to your site. They read the two data locations from
`~/.config/jetsae/env.sh`; `scripts/slurm/env.example.sh` is the template.

## Names you will meet in the code

The code keeps the project's working names, which differ from the paper's.

| In the code | In the paper |
|---|---|
| `configs/rq3`, `results/rq3`, "RQ3" | research question 2 (does the score use the observables?) |
| "RQ1", "RQ2" | research question 1 (how are observables stored?), for jets and for single particles |
| "RQ4" | research question 3 (what the score uses beyond the observables) |
| `configs/bottomup`: B1, B3, C3 | analyses for question 3 (surrogate, energy-flow polynomials, class token) |
| `configs/bottomup`: B2, B4 | analyses for question 2 (score-sensitive directions, latent attribution) |
| `configs/bottomup`: C1 | case studies of single latents (question 1) |
| `discovery` split | exploration split |
| `causal_a` split | causal split; `causal_b` is the half that was never used |
| Freeze 2, 3, 2b, 2c | the four rounds of held-out tests |
| rule D1, rule D2 | the single-latent test, the few-latent test |
| fs4 group | an observable's four-latent group |
| "shrink" | drop in the link between score and observable |
| ADO | share of top–QCD pairs the surrogate orders as the tagger does |

## Tests

```bash
uv run ruff check .
uv run pytest
```

Some tests skip when optional inputs are missing: the FastJet cross-checks without
`--extra physics`, the smoke runs of the held-out runners without data, and the figure test
without the figure config and result tables.

## Credits and licence

Theodore He, Daniel Lu and Josh Sugino. Released under the MIT licence (see `LICENSE`).

The tagger follows the Particle Transformer of Qu, Li and Qian (ICML 2022) in the small
configuration of Rai and Ganguly (arXiv:2605.09881). The TopK SAE code is ported from
`TheoCyHe/esm2-saes-cross-seed-reproducibility` (MIT licence; see `src/jetsae/sae.py`).
