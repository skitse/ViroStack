<h1 align="center">
  <img src="docs/assets/logo.svg" alt="ViroStack" width="460">
</h1>

<p align="center">
  <strong>A modular Snakemake workflow for virome analysis</strong>
</p>

<p align="center">
  <a href="https://snakemake.readthedocs.io/en/stable/"><img alt="Snakemake 9 (9.23.1 or newer)" src="https://img.shields.io/badge/snakemake-9.x-039475?logo=snakemake&logoColor=white"></a>
  <a href="workflow/envs/README.md"><img alt="Deployment: conda" src="https://img.shields.io/badge/deploy-conda-3EB049?logo=anaconda&logoColor=white"></a>
  <a href="docs/usage/running.md"><img alt="Platform: Linux x86_64" src="https://img.shields.io/badge/platform-Linux%20x86__64-555555?logo=linux&logoColor=white"></a>
  <a href="https://github.com/skitse/ViroStack/actions/workflows/ci.yml"><img alt="Tests" src="https://github.com/skitse/ViroStack/actions/workflows/ci.yml/badge.svg"></a>
  <a href="LICENSE"><img alt="License" src="https://img.shields.io/badge/license-MIT-blue"></a>
  <a href="https://doi.org/10.5281/zenodo.25524167"><img alt="DOI" src="https://zenodo.org/badge/DOI/10.5281/zenodo.25524167.svg"></a>
</p>

<p align="center">
  <a href="#quick-start">Quick start</a> ·
  <a href="#choose-a-starting-point">Starting data</a> ·
  <a href="#modules">Modules</a> ·
  <a href="#outputs">Outputs</a> ·
  <a href="#ask-your-ai">AI assistants</a> ·
  <a href="#features">Features</a> ·
  <a href="#documentation">Docs</a> ·
  <a href="docs/usage/quickstart.zh.md">中文</a>
</p>

Build a viral operational taxonomic unit (vOTU) catalog or bring one you already use.
Choose the analyses in a project configuration, then add to the study as your questions change.

![Four starting points lead to a new or imported vOTU catalog. Pick analyses and inspect which results a later run can reuse.](docs/assets/study.svg)

## Highlights

- **Declare the study, not the steps.** Say what you have and which analyses you want. A sample table and one short configuration are enough: ViroStack works out the jobs, tools and databases behind it, and names what is missing before anything runs.
- **Start anywhere.** Begin with raw reads, assemblies, viral sequences, a finished catalog or another workflow's results.
- **Keep the study going.** Add an analysis or change a setting months later. Results that still apply are reused, and one screen shows what is kept, what is computed again and why.
- **Swap the parts, keep the study.** 43 modules to switch on or off, and room for your own. See how far a change reaches before you make it.
- **Know exactly what you ran.** Every run records its code, databases and environments, and one command drafts the methods text for your paper.
- **Bring your AI.** People and assistants follow the same guides, and errors come with the next step to take.

**Alpha release.** Commands, configuration and output columns may still change, and verification varies by module. See the [test records](docs/development/evidence.md) before planning a full study.

> **[Why I started ViroStack](docs/why-virostack.md)** — a student maintainer’s perspective. <br>
> How a study changes over time, what our first AI assistants got wrong, and what still needs testing.

## Where we are heading

Tools, databases and AI models will keep changing. A study should be able to carry on through all of it.
We are starting from the virome and building toward a broad, AI-native and highly trustworthy workflow that connects
with the established pipelines researchers already use, and keeps its value for years.

| Goal | In place today | Next |
|---|---|---|
| **Broad and connected.** Start with the virome, extend to the microbes and functions around it, and work with existing pipelines instead of replacing them. | 43 modules, including MAGs, function and community profiles; your own through `--module-dir`; other workflows' results through [import layouts](docs/usage/import-layouts.md) | Ready-made layouts for widely used pipelines; a review of every module's tools against current benchmarks ([#8](https://github.com/skitse/ViroStack/issues/8)) |
| **AI-native.** Researchers and AI assistants work on the same project, from the same guides. | Bundled skills, `status --json` and six [agent tasks](docs/development/agent-tasks.md) with published results | Repeat the tasks with more models and assistants |
| **Highly trustworthy.** Every result traceable, every module validated on real data, every limit stated. | Recorded code, databases and environments, with open [test records](docs/development/evidence.md) | Run a [public mock community](examples/mock15/README.md) against expected results fixed in advance |
| **Lasting.** A study outlives the tools it started with. | Project locks, previewed upgrades and reuse of results that still apply | Test upgrades and reuse on real, long-running studies |

## Quick start

You need Git and [Conda](https://conda-forge.org/download/) 24.7.1 or newer. Get the code and create the
[controller environment](workflow/envs/README.md#controller), which runs Snakemake:

```bash
git clone https://github.com/skitse/ViroStack.git
cd ViroStack
conda env create -p ~/virostack-controller -f workflow/envs/controller.yaml
conda activate ~/virostack-controller
```

The [synthetic demo](examples/README.md) previews a small QC workflow without downloading databases or running analysis tools.
Choose a new project directory outside this checkout.

```bash
python examples/create_demo.py --project /tmp/virome-demo
python scripts/pipeline.py check --config /tmp/virome-demo/configs/default/config.yaml
python scripts/pipeline.py plan --config /tmp/virome-demo/configs/default/config.yaml
```

For a study with your own paired reads, create a project and inspect its requirements.

```bash
python scripts/pipeline.py init --project /data/study-a --recipe reads-to-votu-abundance
python scripts/pipeline.py doctor --project /data/study-a
```

Open `NEXT-STEPS.md` in the new project. Fill in `samples.tsv`, configure the
[required databases](docs/usage/databases.md), then follow the [run guide](docs/usage/running.md).
Execution targets Linux x86_64, locally or on [Slurm](profiles/README.md).

## Choose a starting point

| What you have | Where to start |
|---|---|
| Paired reads | Start with the `reads-to-votu-abundance` recipe above. |
| Assemblies | Supply each sample’s contigs and skip read preparation and assembly. |
| Viral sequences | Supply candidates for catalog construction or representatives for a fixed catalog. |
| A vOTU catalog and reads | Use `catalog-to-virome-ecology` to work against the existing catalog. |
| Products from another workflow | Describe the supported files and completed stages in an [import layout](docs/usage/import-layouts.md). |

See [configuration](config/README.md) for input columns, existing abundance matrices and optional microbial genome inputs.

## Continue a study

| What changed? | Command |
|---|---|
| An unfinished run was interrupted | `resume` continues the recorded run. |
| Only additional modules are enabled | `add` appends an attempt to the finished run. |
| Other settings changed too | `extend --from-run` prepares a separate run. Use `--dry-run` to review reuse first. |

Keep the source run available. The new project configuration references its files in place.
See [reuse criteria and limits](docs/usage/recovery.md#adding-a-module-with-other-changes-extend).

<details>
<summary>Run lifecycle and commands</summary>

![Project setup, validation, execution, inspection and continuation](docs/assets/lifecycle.svg)

</details>

## Outputs

Depending on the selected modules, a run directory can include `results/<module>/` (with a `status.json` per module), `provenance/` and `report/index.html`. The files most studies start from:

| Result | File (relative to the run directory) |
|---|---|
| vOTU representatives and membership | `results/viral_catalog/representatives.fna`, `membership.tsv`, `members.tsv` |
| Per-sample candidates and quality tiers | `results/viral_detection/<sample>/candidates.fna`, `results/viral_quality/<sample>/quality_summary.tsv` |
| vOTU abundance matrices (the run's default policy, CoverM `primary` unless configured otherwise; each policy also in its own folder, `coverm_primary/`, `breadth_filtered/`) | `results/viral_abundance/votu_tpm.tsv`, `votu_counts_breadth_filtered.tsv`, `votu_rpkm.tsv` (`status.json` there names the policy) |
| Diversity | `results/viral_diversity/alpha.tsv`, `bray_curtis.tsv`, `pcoa_scores.tsv` |
| HTML overview of the run | `report/index.html` |

Every product, module by module: [outputs guide](docs/usage/outputs.md). File states and evidence semantics: [results](docs/usage/results.md).

## Test results

| What was tested | Result |
|---|---|
| Test suite on GitHub (2026-12-25) | 2,722 tests passed and 13 were skipped on each of Python 3.11 to 3.14. All 58 recorded execution plans were unchanged. |
| From reads to abundance on Linux, synthetic reads | An earlier release completed the run in three steps under one run identity, and the independent checks passed. |
| MAG abundance, two real samples and 228 genomes | Close to the source study's own tables: median relative difference about 0.04 %, at most 3.8 %. |
| Our speed fix for the DRAM 1.4.6 GenBank export, 1,000 synthetic contigs | 31.2 s before, 2.04 s after, with byte-identical output. One run each on macOS; not yet run through DRAM-v on Linux. |

Most modules have not run on real data yet. The [test records](docs/development/evidence.md) list every module.
The DRAM timings are in [#10](https://github.com/skitse/ViroStack/pull/10).

## Modules

This checkout includes 43 modules. The blank project template starts with all modules off. Default parameters live in each [module directory](modules/)'s `config.yaml`; inputs, outputs and interpretation limits in the [module guide](docs/modules/README.md).

<details>
<summary>Module inventory and verification levels</summary>

L2 covers synthetic configuration and job graphs. L3 records a tool invocation and L4 a real tool on small test inputs.
See [verification levels](docs/development/evidence.md#verification-levels) for scope and limitations.

<!-- module-levels:start (generated by scripts/module_levels.py; edit the evidence table) -->
| Stage | Modules | What it does | Key tools | Verification ([levels](docs/development/evidence.md#by-module)) |
|---|---|---|---|---|
| Reads | `qc`, `host_filter`, `assembly` | Trimming and filtering, host-read removal, per-sample assembly | fastp, BWA, MEGAHIT | L4 (synthetic) |
| Viral discovery | `viral_detection` | Viral candidates with per-tool evidence (union of selected callers) | VIBRANT, VirSorter2, DeepVirFinder (PyTorch) | L4 (synthetic, DeepVirFinder only) |
| Quality | `viral_quality`, `catalog_quality`, `contamination_flags` | CheckV evidence tiers per sample; separate assessment of representatives; likely-bacterial / plasmid-like vOTU flags (not a filter) | CheckV, geNomad scores, DRAM-v ribosomal proteins | L4 (real resource): `viral_quality`; <=L2: `catalog_quality`, `contamination_flags` |
| Catalog | `viral_catalog` | Dereplicated vOTU representatives with full membership and provenance | BLAST, ANI clustering | L3 (synthetic; L4 before the 2026-11-19 pair ANI change) |
| Abundance and diversity | `viral_abundance`, `viral_diversity` | Counts, TPM, RPKM, depth per abundance policy (default CoverM `primary`); alpha, Bray-Curtis, PCoA | BWA-MEM, CoverM, samtools | L3 (synthetic; L4 before the 2026-11-19 default change): `viral_abundance`; <=L2: `viral_diversity` |
| Viral annotation | `viral_annotation`, `amg_evidence` | Taxonomy, lifestyle, function and AMG evidence (with corrected DRAM-v flags) | geNomad, PhaBOX, IMG/VR, eggNOG-mapper, DRAM-v | <=L2 |
| Host prediction | `host_prediction`, `crispr_host_prediction` | Virus-host links from the default or a custom MAG-based database; public-spacer evidence | iPHoP (WiSH, RaFAH), GTDB-Tk, CrisprOpenDB | <=L2 |
| Gene sharing | `gene_sharing` | Gene-sharing networks and clusters against RefSeq prokaryotic viruses | vConTACT3 | L3 (installation) |
| MAGs | `mag_binning`, `mag_quality`, `mag_collection`, `mag_catalog`, `mag_abundance`, `mag_annotation` | Binning, quality, multi-run collection, dereplication, taxonomy, abundance, function | MetaBAT2, CONCOCT, MaxBin2, DAS Tool, CheckM2, GUNC, dRep, GTDB-Tk, CoverM, eggNOG, KOfam | <=L2: `mag_binning`, `mag_quality`, `mag_collection`, `mag_catalog`, `mag_annotation`; L4 (pilot data, two samples): `mag_abundance` |
| Functional panels | `functional_annotation`, `reference_annotation`, `functional_summary` | Protein panels, HMM profiles, resistance genes, reference viral databases, KEGG/MGE summaries | DIAMOND, HMMER, AMRFinderPlus, ResFinder, MMseqs2, PHROGs, envHOGDB, FAPROTAX | L4 (resource preparation, toy): `functional_annotation`; <=L2: `reference_annotation`, `functional_summary` |
| CRISPR, defense, microdiversity | `crispr`, `defense`, `microdiversity` | Spacer arrays and matches, defense and anti-defense systems, strain-level variation | MinCED, BLAST, DefenseFinder, Bowtie 2, inStrain | <=L2 |
| Community context | `microbial_profiles`, `euk_rrna` | Taxonomic and functional read profiles; eukaryotic rRNA extraction and 18S similarity | Kraken2, MetaPhlAn, HUMAnN, barrnap, SILVA | <=L2 |
| Comparison and trees | `reference_comparison`, `marker_tree`, `mag_virus_integration` | Catalog comparison with reference catalogs, marker phylogenies, virus-MAG integration tables | BLAST, MAFFT, IQ-TREE | <=L2: `reference_comparison`, `marker_tree`; L3 (Linux, synthetic tables): `mag_virus_integration` |
| Summaries and report | `sample_summary`, `result_summary`, `report` | Per-sample QC/assembly/detection tables, cross-tool evidence summaries, HTML report | Python | <=L2 |
<!-- module-levels:end -->

The table lists the 35 staged modules. Eight more are discovered from their own directories and work on
results that other modules or the project have already saved: [`amg_summary`](modules/amg_summary/module.yaml), [`host_summary`](modules/host_summary/module.yaml), [`lifestyle_summary`](modules/lifestyle_summary/module.yaml), [`phabox`](modules/phabox/module.yaml), [`protein_prediction`](modules/protein_prediction/module.yaml), [`reference_novelty`](modules/reference_novelty/module.yaml), [`taxonomy_composition`](modules/taxonomy_composition/module.yaml), [`taxonomy_consensus`](modules/taxonomy_consensus/module.yaml).
Each records its level in `module.yaml`; all eight are at `<=L2`.

</details>

<details>
<summary>Detailed workflow and module diagrams</summary>

![Full workflow including optional modules and explicit external inputs](docs/assets/overview.svg)

<p align="center"><img src="docs/assets/viral-discovery.svg" alt="Viral discovery detail: three callers, union, CheckV tiers, BLAST and ANI clustering, CoverM primary and breadth_filtered abundance, diversity" width="900"></p>

<p align="center"><img src="docs/assets/annotation-host.svg" alt="Annotation and host detail: annotation tools, DRAM-v flag correction and AMG evidence, vConTACT3 gene sharing, host sources kept side by side" width="900"></p>

<p align="center"><img src="docs/assets/mag-track.svg" alt="MAG track detail: binning, DAS Tool, CheckM2 and GUNC, dRep, GTDB-Tk, CoverM abundance, function and virus-MAG integration" width="900"></p>

Thresholds shown are the defaults in [the module templates](modules/); the figures are generated by [`docs/assets/src/make_figures.py`](docs/assets/src/make_figures.py).

</details>

## Ask your AI

The repository includes [usage](skills/virome-use/SKILL.md) and [maintenance](skills/virome-maintain/SKILL.md) skills.
An assistant with terminal access can inspect the project before proposing changes.

> Read `skills/virome-use/SKILL.md`. I have a finished catalog run and want to add annotation.
> Show me what can be reused and what would change. Preview only.

Install the bundled skills with `python scripts/pipeline.py skills install`. See [agent tasks and evaluation](docs/development/agent-tasks.md) for scenarios and trial results.

## FAQ

<details>
<summary>Databases, cluster support, validation and run records</summary>

### Which databases do I need?

Only those of the modules you enable. The `reads-to-votu-abundance` recipe needs five (VIBRANT databases and models, VirSorter2, DeepVirFinder models, CheckV), and `python scripts/pipeline.py check --config CONFIG` names every missing one with how to get it. DeepVirFinder's models are for academic or non-commercial use only; turn the caller off if that does not fit. Guides: [database install guide](skills/virome-use/references/database-install-guide.md), [databases](docs/usage/databases.md), [resource acquisition](docs/usage/resource-acquisition.md).

### Does it run on Slurm?

Yes, through the Slurm executor plugin (`profiles/slurm`) or a cluster-generic profile, and `--stage` splits a run to fit wall-time limits. Recorded Slurm submissions so far are two synthetic QC pilots through `profiles/slurm-generic`; `profiles/slurm` has no recorded run yet, so start a new site with a small pilot. See [running](docs/usage/running.md) and [profiles](profiles/README.md).

### How verified is each module?

Each module has a level in [evidence](docs/development/evidence.md), repeated in the [Modules](#modules) table. The highest recorded level is L4, covering limited real-tool tests. No module has a representative complete run (L5) or a scientific comparison (L6), and modules at `<=L2` have no real-tool run at all. A run on a public mock phage community, with expected results recorded before any run, is [prepared](examples/mock15/README.md) but not yet run.

### Which tools, versions and databases produced my results?

Each run records them. `python scripts/pipeline.py methods --run RUN` writes a methods draft with software versions and citations; `audit` runs read-only checks over the product tables, `export` writes a submission package and `crate` writes RO-Crate metadata. Limits: `audit`, `export` and `crate` are tested on hand-made records only, there are no deposit tables yet, and the RO-Crate output passes the required checks of the official validator on a test record only (no real run yet). See [outputs](docs/usage/outputs.md).

</details>

## Features

The [highlights](#highlights) in more detail.

**Change with care**

- **See the reach of a change.** `python scripts/module_conformance.py --impact NAME` lists the modules downstream of a module and the ones it leaves untouched. The links come from the planned jobs and are checked against what each module declares.
- **Preview before computing.** `extend --dry-run` shows on one screen what is kept, what is computed again and why.
- **Bring your own module.** `--module-dir` adds a module from your own directory without editing the built-in ones. A rehearsal in the test suite swaps one module and checks that unrelated plans stay the same.
- **Update when you decide.** A project lock keeps a project on one frozen release. `upgrade` lists the modules a new version touches before you accept it.

**Know what ran**

- **Recorded runs.** Each run records its code release, database receipts and Conda environments package by package.
- **Plans under test.** 58 recorded execution plans are compared on every change, so an unintended change of a command, script or environment shows up.
- **Ready to write up.** `methods` drafts the methods text with versions and citations, `export` collects tables and `crate` writes RO-Crate metadata.
- **Evidence kept side by side.** Summaries keep each tool's call rather than one merged answer.
- **Inspect the evidence.** See which samples contributed catalog members. A global candidate file carries no sample attribution.
- **Keep a fixed catalog.** Use the same representatives across samples, with reads for abundance estimates.

**From a workstation to a cluster**

- **Workstation or Slurm.** `--stage` splits a run to fit time limits, `--detach` keeps it going after you log out, and `resume` continues after an interruption.
- **Rehearse first.** `run --rehearse` tries the workflow on a small subsample of your reads.
- **Errors that help.** Controller errors have a code, a `NEXT:` step and an entry in the [error guide](docs/usage/errors.md), 123 so far.

**Made for people and their AI assistants**

- **One source of instructions.** `skills install` gives Claude Code, Codex and other assistants the same guides people read. `status --json` tells them how a run is doing.
- **Tried, with results shown.** Six [agent tasks](docs/development/agent-tasks.md) test whether an assistant uses the workflow safely. In the first trial two models passed 4 and 5 of them.

These are features of the software. How far each analysis has been tested is in the [evidence](docs/development/evidence.md).

## Documentation

| Need | Source |
|---|---|
| Step-by-step help (for you or your AI) | [`skills/virome-use`](skills/virome-use/SKILL.md) |
| Getting started in Chinese (中文上手指南) | [Quick start (zh)](docs/usage/quickstart.zh.md) |
| Edit settings | [Configuration](config/README.md) and its module files |
| What each module does | [Module guide](docs/modules/README.md) |
| Install or attach references | [Databases](docs/usage/databases.md) and [resource acquisition](docs/usage/resource-acquisition.md) |
| Run locally/on HPC | [Running](docs/usage/running.md) and [profiles](profiles/README.md) |
| Resume or repair a failed run | [Recovery](docs/usage/recovery.md); start with `python scripts/pipeline.py status --run RUN` |
| An error code | [Error codes](docs/usage/errors.md) |
| Find a specific output file | [Outputs guide](docs/usage/outputs.md) |
| Understand files, states and evidence | [Results](docs/usage/results.md) |
| How far each module is verified | [Evidence](docs/development/evidence.md) |
| Architecture and module responsibilities | [Architecture](docs/development/architecture.md) and [module map](docs/development/module-map.md) |
| Find scientific references | [References](docs/references/README.md) |
| Change code or contribute a fix | [Contributing](CONTRIBUTING.md) and [`skills/virome-maintain`](skills/virome-maintain/SKILL.md) |
| Release history | [Changelog](CHANGELOG.md) |

See [maintenance guidance](skills/virome-maintain/SKILL.md) for investigating a failed run.

The repository holds no research data, databases, environments or run snapshots. Keep projects, runs, support cases, models and databases outside the checkout: `release` copies its declared source directories as they are and does not consult `.gitignore`.

## Citation

Use [CITATION.cff](CITATION.cff) for software metadata. Cite the underlying tools and databases used in your run.
`python scripts/pipeline.py methods --run RUN` lists versions and citations for review.
See the [reference library](docs/references/README.md).

## Developed by

ViroStack is developed and maintained by **Shiqing Wang** (Minzu University of China and University College Cork) with the **Boa Yang Lab** at **Minzu University of China**.

<!-- Optional: lab logo at docs/assets/lab-logo.svg, contributor list, funding acknowledgements (FUNDER, GRANT_ID). -->

Contributions are welcome: see [Contributing](CONTRIBUTING.md).

## License

MIT. See [LICENSE](LICENSE) and [THIRD_PARTY_NOTICES](THIRD_PARTY_NOTICES.md). Third-party programs, databases and model weights keep their own licenses and access conditions.

## Contact

Questions and bug reports: [GitHub issues](https://github.com/skitse/ViroStack/issues). Scientific correspondence: Shiqing Wang (sonnet@muc.edu.cn).
