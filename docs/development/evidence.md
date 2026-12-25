# Evidence and validation

This is the single record of what has been verified. When a module is promoted, update its row
here and nowhere else. Files implementing each module: [module map](module-map.md); what each
module does: [module guide](../modules/README.md).

## Verification levels

| Level | Meaning |
|---|---|
| L1 | Configuration, schema and interface checks |
| L2 | DAG construction, disabled-module and external-input checks (the local suite in `tests/`) |
| L3 | Clean environment construction and actual program invocation |
| L4 | Resource content/index compatibility and real-tool runs on small inputs |
| L5 | Representative complete local and Slurm paths |
| L6 | Scientific result comparison with independent input/output checks |

Each level is distinct: a passing test suite, an environment solve, an installation, a scheduler run
and scientific acceptance establish different things. No module has reached L5 or L6, and every
L3/L4 row below used synthetic or toy input, except `mag_abundance` (two samples of pilot data). When promoting a module, record the exact version,
input, resource identity, environment, result and remaining limits.

## By module

`<=L2` means the module is covered by the local synthetic suite only: none of its tools has run on
data. Its environments, like every rule environment, have an installation and executable-check
record (Workflow-wide records below); that record alone does not raise a module's level.

`Execution content` ties a row at L3 or above to what its module executes. A bound cell names the
[plan-fingerprint](roadmap/design-notes.md#1-plan-fingerprint) scenario and a 12-character digest of
that module's own jobs in it: commands, environments, the code files they name with the helpers those
import, and the environment and pin files. Files count by content, so moving a file without changing
it keeps the digest. Shared rules such as `predict_viral_genes` belong to no module and are not
included. `scripts/check.py` recomputes every digest by a dry run (`python scripts/evidence_digest.py
check`) and fails when one differs. Then either verify again and record the new run, or keep the
record and end the cell with `verified at X; execution content changed since` after the new digest
(the failure prints that cell). The text after the digest says what the binding means:

- `verified at` *commit*: the digest at the verified commit, computed in a worktree of that commit
  with today's `plan_fingerprint.py`, `module_map.py` and `evidence_digest.py`, equals today's, so the
  module's content has not changed since then. It does not say the scenario repeats every parameter of
  the run when the row says so.
- `watched from` *commit*: the record comes from a pilot whose content was not recorded. The digest was
  taken at that commit with a scenario of the module's defaults. It catches later changes; it does not
  say the pilot ran this content.
- `Not bound:` no plan scenario covers what the record verified. `Not yet bound:` a scenario could cover
  it but is missing. Both are exceptions, not passes: the check lists them on every run.

Modules discovered outside the staged inventory record evidence in their own `module.yaml` files.

Rows below L3 have no cell. Nothing in them depends on executed content. The digest is only as wide
as the plan fingerprint: database content, files a command reads without naming them, and settings no
scenario selects are not covered.

| Module | Level | Record | Next gate | Execution content |
|---|---|---|---|---|
| `qc` | L4 (synthetic) | fastp on synthetic paired reads on Linux, through the local executor inside a Slurm allocation and through cluster-generic with a Slurm child job (2 CPUs, 4000 MB, 10 min); 8 reads retained, 5 product identities recorded, sealed jobscript matched the scheduler copy by SHA256 | Representative reads | `alone/qc` `e1315037c4f5` watched from `ea9648c` (2026-11-16); the QC pilots ran an earlier release whose content was not recorded; execution content changed since (2026-11-20, audit V37: the shared helper `catalogs/common.py` changed (its FASTA reader also reads gzip); this module reads no FASTA through it, so commands and outputs are unchanged). D6 adds a sample feature projection tested on inert saved reports. 2026-11-21, goal acceptance-fixes F5: the shared product-cell checks in `lib/contracts.py` and `lib/feature_products.py` refuse number cells with underscores, surrounding spaces or non-decimal text; they validate saved products only, so commands and outputs are unchanged. 2026-11-27, merge of main `62be708` into plugin-refactor: `lib/tables.py` writes result tables with the normal file mode instead of mkstemp's 0600 (main `88b5dd2`); table contents and commands unchanged. 2026-12-05, R28 (owner decision B): the producer scripts write the public state word in status.json (completed, empty_candidates, filtered_all) instead of the older succeeded, no_candidates, all_filtered; only that word changes, no command, table or scientific output. 2026-12-25, refactoring of the framework code: shared files under `workflow/scripts` were split into shorter functions and typed; the planned jobs and commands are unchanged, compared by reading and by dry run, not by running a tool. |
| `host_filter` | L4 (synthetic) | BWA-MEM 0.7.19, SAMtools 1.23.1 in end-to-end HPC run 86599 (release f01a6ed, Linux, local executor in a Slurm allocation, environments built from pin files): synthetic host pairs removed, non-host pairs kept; the fixture's independent checker passed | Real host genome, representative data | `verified/e2e_86599` `2ae2f659c45f` verified at `f01a6ed` (run 86599; equal digest at that commit; module selection and settings from that run's recorded methods); execution content changed since (2026-11-20, audit V37: the shared helper `catalogs/common.py` changed (its FASTA reader also reads gzip); this module reads no FASTA through it, so commands and outputs are unchanged) 2026-12-05, R28 (owner decision B): the producer scripts write the public state word in status.json (completed, empty_candidates, filtered_all) instead of the older succeeded, no_candidates, all_filtered; only that word changes, no command, table or scientific output. |
| `assembly` | L4 (synthetic) | MEGAHIT 1.2.9 in end-to-end HPC run 86599 (release f01a6ed, Linux, local executor in a Slurm allocation, environments built from pin files): two contigs (5,380 and 4,990 bp), each a substring of its known source (phiX174, synthetic); independent checker passed | Representative data, memory sizing | `verified/e2e_86599` `8295ee9723de` verified at `f01a6ed` (run 86599; equal digest at that commit; module selection and settings from that run's recorded methods); execution content changed since (2026-11-20, audit V37: the shared helper `catalogs/common.py` changed (its FASTA reader also reads gzip); this module reads no FASTA through it, so commands and outputs are unchanged) D6 adds a projection or receipt for saved output. Its compatibility tables were checked on inert fixtures. 2026-11-21, goal acceptance-fixes F5: the shared product-cell checks in `lib/contracts.py` and `lib/feature_products.py` refuse number cells with underscores, surrounding spaces or non-decimal text; they validate saved products only, so commands and outputs are unchanged. 2026-11-27, merge of main `62be708` into plugin-refactor: `lib/tables.py` writes result tables with the normal file mode instead of mkstemp's 0600 (main `88b5dd2`); table contents and commands unchanged. 2026-12-05, R28 (owner decision B): the producer scripts write the public state word in status.json (completed, empty_candidates, filtered_all) instead of the older succeeded, no_candidates, all_filtered; only that word changes, no command, table or scientific output. 2026-12-25, refactoring of the framework code: shared files under `workflow/scripts` were split into shorter functions and typed; the planned jobs and commands are unchanged, compared by reading and by dry run, not by running a tool. |
| `viral_detection` | L4 (synthetic, DeepVirFinder only) | DeepVirFinder PyTorch protocol (PyTorch 2.5.1, 8 workers, models registered read-only) in end-to-end HPC run 86599 (release f01a6ed, Linux, local executor in a Slurm allocation, environments built from pin files): phiX174 contig score 0.99999 (p 0.0005) selected, synthetic non-viral contig score 0.60 rejected; prediction table passed the new completeness check. VIBRANT and VirSorter2 not run (VirSorter2 has since run once through its wrapper outside the workflow, 2026-11-21; Workflow-wide records) | VIBRANT and VirSorter2 runs, candidate comparisons | `verified/viral_detection_dvf` `54342469611a` verified at `f01a6ed` (run 86599; equal digest at that commit); DeepVirFinder only with module defaults, not yet compared with the run's effective configuration; on 2026-11-16 the bundled `dvf.py` was replaced by the pinned upstream file plus `viro-stack.patch` (new job `prepare_dvf_script`, new script path, new `deepvirfinder_upstream` key) and the script that runs has the same SHA-256 as the one in run 86599 (checked), so the Level is kept; execution content changed since (2026-11-19, audit V22: `merge_candidates.py` adds the overlap-support columns to `sources.tsv`; candidates, their IDs and `source_tools` unchanged, the DeepVirFinder command text unchanged. 2026-11-20, audit V37: the FASTA reader shared through `catalogs/common.py` and `lib/fasta.py` also reads gzip, and a script that hands the FASTA to a tool hands it the plain text; a plain FASTA gives the same records and reaches the tools as the same file as before (`tests/test_fasta_gzip_entries.py`), rule commands unchanged. 2026-11-20, local candidate-adapter pilot: the same configured candidates use the same rule and command. The legacy and named input interfaces write the same FASTA, sources and status on three synthetic fixtures. No tools were run for the adapter change; 2026-11-20: the normal DAG uses named caller adapters. Tests preserve valid legacy merges and exercise explicit, hash-bound geNomad input on a fixture. The DeepVirFinder program itself was not rerun. D3 adds a typed identity projection from the existing source ledger and status. Synthetic fixtures cover the projection, and the recorded DeepVirFinder verification remains specific to the historical native run.) D6 adds a projection or receipt for saved output. Its compatibility tables were checked on inert fixtures. 2026-11-21, goal acceptance-fixes F5: the shared product-cell checks in `lib/contracts.py` and `lib/feature_products.py` refuse number cells with underscores, surrounding spaces or non-decimal text; they validate saved products only, so commands and outputs are unchanged. 2026-11-27, merge of main `62be708` into plugin-refactor: `lib/tables.py` writes result tables with the normal file mode instead of mkstemp's 0600 (main `88b5dd2`); table contents and commands unchanged. 2026-12-05, R28 (owner decision B): the producer scripts write the public state word in status.json (completed, empty_candidates, filtered_all) instead of the older succeeded, no_candidates, all_filtered; only that word changes, no command, table or scientific output. 2026-12-25, refactoring of the framework code: shared files under `workflow/scripts` were split into shorter functions and typed; the planned jobs and commands are unchanged, compared by reading and by dry run, not by running a tool. |
| `viral_quality` | L4 (real resource) | CheckV 1.1.1 (DIAMOND 2.0.4, HMMER 3.4, pyrodigal 3.7.0, pyrodigal-gv 0.3.2, 4 threads) with database v1.5 (schema 2 receipt: 91 files, 3 directories, 6,834,680,055 bytes; identity matched before and after the run); mixed reference/synthetic input gave 2 candidates, 1 retained; empty input gave `no_candidates`; independent checker passed | Completeness accuracy, no-hit behaviour, upstream checksum, other database versions | `alone/viral_quality` `e8ab01540cbc` watched from `ea9648c` (2026-11-16); the CheckV pilot's content was not recorded; execution content changed since (2026-11-17: `checkv_policy.py` writes `NA` instead of `0.0` in the `contamination` column of `decisions.tsv` when CheckV gave no estimate; tier decisions unchanged. 2026-11-19, audit V22: a parent with several CheckV viral regions, which used to stop the step, is split and its regions go through CheckV a second time, new output `region_quality_summary.tsv`; other inputs give the same decisions, with new columns; the second pass has not run with real CheckV. 2026-11-19, decision B4-D2: every CheckV viral region, also a provirus's only one, goes through that second pass and is selected on its own row, so an input with a provirus gets other region quality rows and genome-tier decisions than the pilot's code would give; at the default thresholds community retention depends on length alone, so the recorded retained count cannot change; inputs without a host region give the same decisions; new column `proviral_in_rerun`; the second pass has still not run with real CheckV. 2026-11-20, audit V37: the FASTA reader shared through `catalogs/common.py` and `lib/fasta.py` also reads gzip, and a script that hands the FASTA to a tool hands it the plain text; a plain FASTA gives the same records and reaches the tools as the same file as before (`tests/test_fasta_gzip_entries.py`), rule commands unchanged. 2026-11-20, audit V63: an opt-in imported candidate sidecar is verified against sequence SHA-256 before caller support contributes to community selection. Synthetic CLI and planning only for this option. The existing native rule's default command and tier policy remain as before; 2026-11-20: native CheckV parent and subsequence identities are verified. The exact caller threshold is now explicit at its historical default. New gates were tested on fixtures.) D6 adds a projection or receipt for saved output. Its compatibility tables were checked on inert fixtures. 2026-11-21, goal acceptance-fixes F5: the shared product-cell checks in `lib/contracts.py` and `lib/feature_products.py` refuse number cells with underscores, surrounding spaces or non-decimal text; they validate saved products only, so commands and outputs are unchanged. 2026-11-27, merge of main `62be708` into plugin-refactor: `lib/tables.py` writes result tables with the normal file mode instead of mkstemp's 0600 (main `88b5dd2`); table contents and commands unchanged. 2026-12-05, R28 (owner decision B): the producer scripts write the public state word in status.json (completed, empty_candidates, filtered_all) instead of the older succeeded, no_candidates, all_filtered; only that word changes, no command, table or scientific output. 2026-12-25, refactoring of the framework code: shared files under `workflow/scripts` were split into shorter functions and typed; the planned jobs and commands are unchanged, compared by reading and by dry run, not by running a tool. |
| `viral_catalog` | L3 (synthetic; L4 before the 2026-11-19 pair ANI change) | Before the change (CheckV anicalc, now `ani_method: checkv_anicalc`): real BLAST 2.17.0 and bundled ANI helpers, one thread per BLAST call; three independent projects (two concurrent on one node, sharing a prepared environment) each gave 3 candidates in the 2 expected clusters; release, environment payload and prefix metadata unchanged. Lowered because the default method changed (audit V03, `ani_method: unique_columns`, BLAST output with `btop`) and that run cannot be repeated locally: the changed code has run with a real tool only at script level, `build_catalog.py` database, shard and finish steps with BLAST+ 2.16.0 on macOS arm64, outside the catalog environment and outside Snakemake, on four synthetic sequences (a tandem duplicate, a minus-strand copy with an insertion and a deletion, an unrelated sequence); each `ani_method` gave its expected clusters (opt-in test in `tests/test_catalog_pair_ani.py`) | Pinned-environment run (BLAST 2.17.0) of the changed protocol through `pipeline.py`; viral identity, concurrent reference-database use | `alone/viral_catalog` `d5b21fc53af3` watched from `ea9648c` (2026-11-16); the pilot projects' content was not recorded; execution content changed since (2026-11-19: pair ANI by unique columns as the default, `btop` in the BLAST output. 2026-11-19, decision B4-D3: `pair_ani_audit.tsv` is a declared result in `results/viral_catalog/`, and aniclust runs a second time with the outcomes of all order-sensitive pairs reversed, reported in `status.json`; clusters unchanged; the opt-in real-BLAST test passed again with BLAST+ 2.16.0 on macOS arm64, outside Snakemake, but its four sequences give no order-sensitive pair, so the second aniclust run has run only on synthetic ANI rows. 2026-11-20, audit V37: the FASTA reader shared through `catalogs/common.py` and `lib/fasta.py` also reads gzip, and a script that hands the FASTA to a tool hands it the plain text; a plain FASTA gives the same records and reaches the tools as the same file as before (`tests/test_fasta_gzip_entries.py`), rule commands unchanged; 2026-11-20, goal audit-batch5 K5: `pair_ani_audit.tsv` gains `shorter_sequence_coverage` and `passes_only_in_reverse` (audit V33 part (a)), clusters unchanged, synthetic tests only; `inputs.viral_candidates` is collected once without a sample (audit V50), which changes results only for runs that use it; 2026-11-20: native catalog delivery verifies candidate identities and cluster self-membership, and retries require fresh BLAST products. The new checks ran on deterministic fixtures. D3 adds a typed catalog projection after the existing membership and representative jobs. The projection was exercised with synthetic inputs. D5 publishes saved membership counts and labels as a typed feature sidecar, checked against frozen table fixtures.) 2026-11-21, goal acceptance-fixes F5: the shared product-cell checks in `lib/contracts.py` and `lib/feature_products.py` refuse number cells with underscores, surrounding spaces or non-decimal text; they validate saved products only, so commands and outputs are unchanged. 2026-11-27, merge of main `62be708` into plugin-refactor: `lib/tables.py` writes result tables with the normal file mode instead of mkstemp's 0600 (main `88b5dd2`); table contents and commands unchanged. 2026-12-05, R28 (owner decision B): the producer scripts write the public state word in status.json (completed, empty_candidates, filtered_all) instead of the older succeeded, no_candidates, all_filtered; only that word changes, no command, table or scientific output. 2026-12-21: this manifest declares the tables result_summary reads from the module (legacy_summary_sources); no command changes. 2026-12-25, refactoring of the framework code: shared files under `workflow/scripts` were split into shorter functions and typed; the planned jobs and commands are unchanged, compared by reading and by dry run, not by running a tool. |
| `viral_abundance` | L3 (synthetic; L4 before the 2026-11-19 default change) | Breadth-filtered matrices equal a direct re-implementation and the source aggregator byte for byte on a hand-computed fixture. In end-to-end HPC run 86599 (release f01a6ed, Linux, local executor in a Slurm allocation, environments built from pin files), BWA-MEM and samtools ran in the abundance environment and the split breadth-filtered rules mapped all 2,018 phiX174 reads to its vOTU (TPM 10^6); that run's viral_abundance settings were the template of f01a6ed (`default_policy: breadth_filtered`, `coverm_policies: []`; the scenario `verified/e2e_86599` takes module selection and non-default settings from the run's recorded methods), so CoverM did not run. Before abundance policies existed (protocol `bwa_coverm_primary_strict`, records of 2026-11-10, before commit e35b01e), a two-sample BWA/CoverM run with a verified catalog input passed an independent check of every alignment, a true-zero reference, unmapped reads, both policy matrices and 28 product identities; its effective settings are not recorded in this repository (that template had primary identity 90 %, aligned 75 %, MAPQ 0, breadth 0.75) and it ran the CoverM rules before the policy split. Lowered (decision B4-D16 item 9) because no recorded real run is shown to have used the default policy since B3-D3, CoverM `primary` (identity 90 %, aligned 75 %, MAPQ 0, breadth 0.75) through `viral_coverm_profiles` and `summarize_viral_coverm`: run 86599 computed breadth_filtered only, and the two-sample run's settings cannot be compared | Pinned-environment run of the default plan (CoverM `primary`) through `pipeline.py`; representative data | `verified/e2e_86599` `68595dc3a71c` verified at `f01a6ed` (run 86599; equal digest at that commit; module selection and settings from that run's recorded methods); execution content changed since (2026-11-19, audit V04: `breadth_filtered` counts, breadth and depth come from primary alignments only, checked with samtools 1.22 on macOS on a synthetic SAM, not in the pinned environment; decision B3-D3: the default policy is CoverM `primary`, so the default plan adds `viral_coverm_profiles` and `summarize_viral_coverm`, which run 86599 did not run; decision B4-D5: breadth_filtered writes `breadth_filtered/` and the new job `publish_viral_abundance_default` copies the default policy's tables to the unprefixed names, run with the summary jobs' planned commands on hand-written mapping and CoverM tables, not with the tools; none of these changes repeated on HPC. 2026-11-20, audit V37: the FASTA reader shared through `catalogs/common.py` and `lib/fasta.py` also reads gzip, and a script that hands the FASTA to a tool hands it the plain text; a plain FASTA gives the same records and reaches the tools as the same file as before (`tests/test_fasta_gzip_entries.py`), rule commands unchanged. 2026-11-20, goal audit-batch5 A5: the shared `lib/states.py` also reads result_summary's earlier word `provided` as `completed` (decision B5-D4); viral_abundance writes no such word, so commands and outputs are unchanged D3 adds typed abundance manifests after the existing matrix jobs. Synthetic tests confirm the default and enabled-policy matrix bindings without changing the native commands or matrices.) 2026-11-21, goal acceptance-fixes F5: the shared product-cell checks in `lib/contracts.py` and `lib/feature_products.py` refuse number cells with underscores, surrounding spaces or non-decimal text; they validate saved products only, so commands and outputs are unchanged. 2026-12-05, R28 (owner decision B): the producer scripts write the public state word in status.json (completed, empty_candidates, filtered_all) instead of the older succeeded, no_candidates, all_filtered; only that word changes, no command, table or scientific output. 2026-12-25, refactoring of the framework code: shared files under `workflow/scripts` were split into shorter functions and typed; the planned jobs and commands are unchanged, compared by reading and by dry run, not by running a tool. |
| `viral_annotation` | <=L2 | DRAM-v flag correction covered by local tests. The DRAM-v context step's VirSorter2 call ran once through its wrapper with the context flags, outside the workflow (2026-11-21, Workflow-wide records); DRAM-v itself has not run | Each selected tool and database | |
| `mag_binning` | <=L2 | | Binning tools | |
| `mag_quality` | <=L2 | | CheckM2/GUNC runs | |
| `mag_collection` | <=L2 | | Real-tool run | |
| `mag_catalog` | <=L2 | | Dereplication and taxonomy runs | |
| `mag_abundance` | L4 (pilot data, two samples) | CoverM 0.8.0 `genome --coupled` with strobealign 0.18.0 and samtools 1.23.1 (the `coverm` environment built from its pin file) on the 228 dereplicated MAGs of the source study and the QC reads of CK0_1 and PHBFH_e_1 (86.9 million read pairs for CK0_1), through `pipeline.py` with the Slurm profile of the route-2 pilot's part B project (run-002, release 0e7eb1bd1887 of commit `04bb4a6`, 2026-11-24, module defaults). Compared with the source study's tables: same rows, unmapped 35.455723 % against 35.455738 % (CK0_1), median relative difference about 0.04 %, at most 3.8 %; one CK0_1 job outside the workflow with the same command, environment and reads but the genomes in the source run's directory order matched all 687 cells, so the difference is the genome order (CHANGELOG). Before the strobealign pin (0.20.0, run-001) the median difference was about 1 % | Output contract checks on more samples; independent check of the relative abundance | `alone/mag_abundance` `635d9d3f94cb` watched from the merge of main `62be708` into plugin-refactor (2026-11-27). The record is main's: digest `462bcd0014af` verified at `04bb4a6` (part B run-002). On this branch the CoverM command differs only in the script path (`modules/mag_catalog/scripts/operations.py`), the `coverm` environment files equal main's, and the module also runs the declared `publish_mag_abundance_sample_receipt` job; this branch has not run the module 2026-12-05, R28 (owner decision B): the producer scripts write the public state word in status.json (completed, empty_candidates, filtered_all) instead of the older succeeded, no_candidates, all_filtered; only that word changes, no command, table or scientific output; execution content changed since (2026-12-25, refactoring of the framework code: shared files under `workflow/scripts` were split into shorter functions and typed; the planned jobs and commands are unchanged, compared by reading and by dry run, not by running a tool). |
| `mag_annotation` | <=L2 | | eggNOG/KOfam/DIAMOND runs | |
| `host_prediction` | <=L2 | | iPHoP, WiSH, RaFAH runs | |
| `gene_sharing` | L3 (installation) | vConTACT3 3.2.4 in an isolated Linux environment: dependency check, CLI version/help, MMseqs2 18.8cc5c and Networkit 11.0 checks passed; the 15 source Python files, version file and HTML template matched source. Installed `tqdm` is 4.66.3 (Conda metadata still lists 4.70.0) | Reference database, sample analysis | `alone/gene_sharing` `71609399f013` watched from `ea9648c` (2026-11-16); the installation's content was not recorded; execution content changed since (audit V27 added the empty-catalog path; audit R28 added gzip catalog staging with the original file hash preserved; the installation is unchanged). Issue #6 changes omission checks for query IDs. The changed adapter was exercised with synthetic exports. 2026-12-15: the digest now also covers `vcontact3.post-deploy.sh`, which is unchanged (the post-deployment script counts as part of the environment); the installation is unchanged. 2026-12-05, R28 (owner decision B): the producer scripts write the public state word in status.json (completed, empty_candidates, filtered_all) instead of the older succeeded, no_candidates, all_filtered; only that word changes, no command, table or scientific output. |
| `functional_annotation` | L4 (resource preparation, toy) | Real DIAMOND 2.0.4 build and search on a 69-amino-acid toy resource: exact query gave a unique 100% hit, no-hit query no row; schema 2 registration, read-only attachment, reuse of a ready version, rejection of truncated and wrong-checksum downloads, same-version lock (the loser cleaned up before the winner published; the reverse order is untested). The module's own rules are <=L2 | Official databases | Not bound: the record covers database preparation, which no plan scenario runs; the module's own rules are <=L2 |
| `microbial_profiles` | <=L2 | Bracken is not implemented | Kraken2/MetaPhlAn/HUMAnN runs | |
| `crispr` | <=L2 | | Tool runs, output contract | |
| `defense` | <=L2 | | Tool runs | |
| `microdiversity` | <=L2 | inStrain environment (source-recorded 1.12.0, Python 3.14) installed and passed its executable check in the release 9d9313d pilot, which produced its pin file; inStrain has not run on data | inStrain run | |
| `reference_annotation` | <=L2 | PHROGs is metadata normalization, not similarity search | Resource and tool runs | |
| `euk_rrna` | <=L2 | | barrnap/SILVA runs | |
| `catalog_quality` | <=L2 | The CheckV pilot ran through `viral_quality` | This module's CheckV run | |
| `contamination_flags` | <=L2 | Hand-made geNomAD/DRAM-v tables only; the geNomAD aggregated-classification path and columns kept by `viral_annotation` are not yet checked against a real geNomAD run | Real geNomAD/DRAM-v outputs | |
| `result_summary` | <=L2 | | Real producer outputs | |
| `amg_evidence` | <=L2 | Genome-context columns and the opt-in demotion tested on a hand-made 10 kb contig | Real DRAM-v/CheckV inputs | |
| `functional_summary` | <=L2 | KEGG argument wiring repaired; no earlier successful run is known | Real-tool and input-contract checks | |
| `mag_virus_integration` | L3 (Linux, synthetic tables) | Two real Snakemake rules in a prebuilt `core-python` environment; opt-in test, needs `VIROME_TEST_CONDA_PREFIX` (skipped otherwise, including in CI); passed on Linux | MAG science tools | `alone/mag_virus_integration` `ac04aa4e7f8d` watched from `ea9648c` (2026-11-16); the opt-in test uses its own configuration, whose content was not recorded; execution content changed since (audits V15 and V40, function table adapters and audit R28 join status, see CHANGELOG; local CLI tests cover typed/legacy and empty/no-edge/with-edge states) |
| `reference_comparison` | <=L2 | | Reference identities | |
| `marker_tree` | <=L2 | | Tree-tool runs | |
| `sample_summary` | <=L2 | | Real upstream outputs | |
| `viral_diversity` | <=L2 | | Real abundance matrix | |
| `crispr_host_prediction` | <=L2 | | CrisprOpenDB checkout run | |
| `report` | <=L2 | | Real products | |

D3 typed product projection evidence is synthetic only. Historical native-tool evidence
covers the earlier runs and revisions named in the table. The execution digests track the
current planned module content, including the added projection rules.

## Workflow-wide records

- **Controller:** a clean Linux controller with pinned Snakemake/executor versions passed its
  dependency check on the target HPC (an earlier failed bootstrap is recorded privately).
- **Environments:** all 43 rule environments are declared by YAML plus a Snakemake pin file
  (`workflow/envs/NAME.linux-64.pin.txt`, exact package URLs and MD5s) and build from it on
  Linux x86_64. 31 pin files come from the HPC installation pilot of release 9d9313d, where each
  environment installed and passed its executable checks; 11 (abundance, bracken, catalog, checkv,
  core-python, crispropendb, diamond, dramv, fastp, humann, mag-binning) from a fresh HPC build in
  job 86560 (installed, smoke commands passed); vcontact3 from job 86568 (installed, post-deploy
  and smoke commands passed). The end-to-end HPC run 86599 built the environments it used from
  these pin files. Installation and smoke commands show that a tool starts, not that it gives
  correct results; module levels above count only runs on data. Details: `CHANGELOG.md`. The
  `virsorter2` pin file was replaced on 2026-11-21 (next item).
- **VirSorter2 environment and run, DRAM-v database check (2026-11-21, login node of the target HPC,
  working tree of the `paper-route2-v2` changes before commit):**
  - Environment: the new `virsorter2` pin file was solved offline for linux-64 (conda 24.7.1, libmamba)
    from that day's cached conda-forge and bioconda repodata; its 194 packages were fetched with MD5
    checks, and Snakemake 9.27.1 built the environment from the pin file the way `prepare` does
    (`--software-deployment-method conda --conda-create-envs-only`; `conda-meta/history` names the pin
    file). `pipeline.py envs lock --only virsorter2` on that environment reported `unchanged`.
    `virsorter --help`, `hmmsearch -h` (3.4), `lastal --version` (1651) and imports of scikit-learn
    0.22.1, NumPy 1.23.5, SciPy 1.10.1, pandas 1.2.5, imbalanced-learn 0.7.0, screed 1.1.3 and
    Snakemake 5.26.0 succeeded. `prepare`'s own smoke step was not run.
  - Run, outside the workflow: `run_virsorter_checked.py --prep-for-dramv --keep-original-seq
    --min-length 1500 --jobs 2` (the DRAM-v context step's flags) on 15,445 bp of public sequence
    (phiX174, NC_001422.1, from the RefSeq viral release on the cluster, and the first 10 kb of
    *Corynebacterium diphtheriae* NZ_LN831026.1 from pyrodigal's test data), against a hard-link view of
    the mp75 VirSorter2 2.2.4 database (setup of 2026-06-22) without its `conda_envs/` and `.snakemake/`.
    VirSorter2's Snakemake command had no `--use-conda` or `--conda-prefix`; 103 steps took 6.5 min.
    phiX174 was called (`ssDNA`, max_score 0.527, one hallmark gene, 7 genes in the DRAM-v affiliation
    file), the bacterial fragment was not, and the wrapper's native output checks passed. Listings of
    the database view (type, size, mtime, inode, link count and mode of 32 entries) and of the installed
    VirSorter2 package (168 entries) were identical before and after, no `~/.virsorter` was written, and
    the template VirSorter2 read equals the mp75 run's `template-config.yaml` apart from `DBDIR`. Not
    run: the module rules (`call_viruses.py` discovery, `annotation_viral_context`), DRAM-v with this
    context, a Slurm job and larger input; module levels are unchanged.
  - DRAM-v: `manage.py validate --resource dramv --structure-only` on a hard-link view of the mp75 DRAM
    1.4.6 database (76,430 files) accepted it, with `dram_config` naming `kegg` and `uniref` absent and
    KOfam as the KO source. No content was hashed; the full registration is a separate Slurm job.
  - Checked only on paper or with stand-ins: `tool-setup --resource virsorter2` with
    `--skip-deps-install` and the move of `.snakemake/` (a fake conda in tests; the real download was not
    run), the bundled VirSorter2 registry patterns (compared with the database's file list, not
    registered with the bundled entry), and Python 3.8 support of `call_viruses.py` and
    `annotation/context.py` beyond compiling them and running `--help` in the new environment.
- **Slurm:** the only recorded Slurm submissions are the two QC pilots above, on one site and one
  earlier frozen release, through the [slurm-generic](../../profiles/README.md) status adapter.
  The end-to-end HPC run 86599 was one Slurm job running the local executor (release f01a6ed):
  `run --stage reads`, `resume --stage viruses` and `resume` each succeeded under one run
  identity. The `slurm` profile (official Slurm executor plugin) has no recorded run.
- **Release isolation:** in a maintenance exercise an agent with only the repository, the
  maintenance skill and a case found and fixed an injected interface error (absent from production
  source); the fixed release and a new run passed the abundance fixture. Resuming the old run with
  changed code was refused before a new attempt or writer; its logs and provenance stayed unchanged
  (Snakemake diagnostic/cache entries were added).
- **Local suite:** on 2026-11-11, revision `37be94d` plus the uncommitted working-tree changes of
  that day (the `check` input-inspection fix and these documentation changes), macOS arm64,
  Python 3.14.4, Snakemake 9.23.1: `python scripts/check.py` passed, with 914 passed, 5 skipped,
  0 failed in pytest. Skipped: numpy not installed (`viral_diversity`), two optional comparisons
  with the migration source and one source-aggregator comparison (sources not configured), and
  the Linux-only MAG DAG execution. Earlier, on revision `f3e9860`, the profile tests and the MAG
  integration test passed separately on Linux.
- **Source helpers:** the CheckV ANI helpers are modified copies of CheckV scripts (the source of the
  modification is unconfirmed; [licence inventory](licensing.md)); since 2026-11-19 `anicalc.py` runs
  only with `viral_catalog.ani_method: checkv_anicalc`, and the default pair ANI is ViroStack's own
  `catalogs/pair_ani.py`; FAPROTAX's `collapse_table.py` is
  copied from the source; DeepVirFinder's script is no longer bundled and is built from the pinned
  upstream file plus a patch at run time. DeepVirFinder models and the FAPROTAX database are external. Resource wiring fixes:
  [resource review](resource-review.md).

## Not yet tested

- Real-tool runs for every `<=L2` module, and comparison of each environment with its source.
- Representative data locally and on Slurm, beyond the QC pilot.
- Concurrent projects sharing resources, interrupted or ambiguous submission recovery.
- Scientific comparison (L6) for any module.

## What the suite must keep covering

- Projects with matching sample names stay isolated; configuration discovery is explicit.
- Disabled modules never run through `pipeline.py` or native Snakemake.
- Same identifiers with different sequence content are never silently joined.
- Missing IDs, true zeros and unexecuted modules stay distinguishable.
- Same-run science changes are rejected; resource retries keep their attempt records.
- Shared resources stay unchanged during analyses; bad downloads, traversal archives, stale locks,
  wrong checksums, empty resources and invalid indexes fail visibly.
- Code releases stay stable while development and queued jobs coexist.
- A private diagnosis can yield a minimal public reproducer without the study data.

Scientific regression uses both the prior implementation and independently calculable fixtures,
with positive/negative and empty cases, candidate overlap, trimming, representative membership and
evidence joins; method changes are reported apart from migration effects. AI forward tests give an
independent agent only the repository, the relevant skill and a realistic task (configuration, a
missing resource, a failure diagnosis, a patch, a contribution) and judge the files and commands it
produces.

## Release gates

Before a public release: license clearance for code, models and test data; citation ownership;
validated supported environments and resources; a real scheduler pilot; checked documentation
examples. `v0.1.0-alpha.1` (2026-12-22) is public under the MIT licence as an alpha: not every gate
above is met, and the release notes say so. Modules without real-tool evidence may
stay visible but are not advertised as production-supported.
