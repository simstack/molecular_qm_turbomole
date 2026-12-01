# CHANGELOG

<!-- version list -->

## v0.28.5 (2026-12-01)

### Bug Fixes

- Remove tasks=1 from turbomole slurm defaults (mutually exclusive with tasks_per_node)
  ([`285dc95`](https://github.com/simstack/molecular_qm_turbomole/commit/285dc955c7f508031bf9bcfdb072fa6009bcb24c))

### Testing

- Guard turbomole slurm defaults against tasks/tasks_per_node conflict
  ([`8db3bfa`](https://github.com/simstack/molecular_qm_turbomole/commit/8db3bfaa2b60daad14704f21ba8e13a1f8b5e6a0))


## v0.28.3 (2026-11-02)

### Bug Fixes

- Remove turbomole3 now that the workflow lives in jia-project
  ([`ae13753`](https://github.com/simstack/molecular_qm_turbomole/commit/ae1375383336f046625eb1c137678180e909cdd6))


## v0.28.2 (2026-11-02)

### Bug Fixes

- Require semiempirical input so node registration can resolve it
  ([`f245356`](https://github.com/simstack/molecular_qm_turbomole/commit/f24535616619e2a4ab5925832dfa6e0e9f1a0635))


## v0.28.1 (2026-11-02)

### Bug Fixes

- Keep turbomole2 files, final molecule, and orbital energies on QMResult
  ([`b0fcb69`](https://github.com/simstack/molecular_qm_turbomole/commit/b0fcb69b046cb76b065f300b27f3b4af952037f2))


## v0.28.0 (2026-11-02)

### Features

- Add turbomole3 that runs preoptimizer steps then turbomole2
  ([`6a041ed`](https://github.com/simstack/molecular_qm_turbomole/commit/6a041ed5b461dc956f3116b055eb191cc257aa07))


## v0.27.1 (2026-11-02)

### Bug Fixes

- Return turbomole2 outputs and logs when a run fails
  ([`207616a`](https://github.com/simstack/molecular_qm_turbomole/commit/207616aab3080f76f8760de1539463788bd49939))


## v0.27.0 (2026-11-02)

### Bug Fixes

- Require TurbomoleQMInput2 for the multistep optimizer
  ([`e1ae75e`](https://github.com/simstack/molecular_qm_turbomole/commit/e1ae75ef5a33562d2a83bdbce0c38b25e8b08940))

### Features

- Overwrite QM functional and dispersion in hyperpolarizibility2
  ([`e85bbd1`](https://github.com/simstack/molecular_qm_turbomole/commit/e85bbd1e1dc5c3c1173e13182c82dd330f93320d))


## v0.26.0 (2026-10-24)


## v0.25.1 (2026-10-22)


## v0.25.0 (2026-10-22)

### Features

- Add parallel environment configuration for Turbomole execution
  ([`c61e789`](https://github.com/simstack/molecular_qm_turbomole/commit/c61e789bdf2d31f33b4965c283c48389136e762c))


## v0.24.0 (2026-10-07)

### Features

- Export ricc2 inputs and outputs before a job is killed.
  ([`4a0b9f6`](https://github.com/simstack/molecular_qm_turbomole/commit/4a0b9f63a87c691dd6112a150f328f63ab4926d2))


## v0.23.0 (2026-10-07)

### Features

- Add monitored progress tracking to turbomole_ricc2
  ([`dca9376`](https://github.com/simstack/molecular_qm_turbomole/commit/dca937664e53a990747e9bc14f4d66127bb049e6))


## v0.22.0 (2026-10-07)

### Features

- Improve handling of multiplicity in ADC(2) and general QM workflows
  ([`711fb9c`](https://github.com/simstack/molecular_qm_turbomole/commit/711fb9c8913635bb815a3eab0a084e4ac8240c1c))


## v0.21.0 (2026-09-30)


## v0.20.0 (2026-09-30)


## v0.19.0 (2026-09-22)


## v0.18.0 (2026-09-21)


## v0.17.0 (2026-09-21)

### Features

- Add `remove_control_data_groups` utility and enforce normal termination checks
  ([`7d7efbf`](https://github.com/simstack/molecular_qm_turbomole/commit/7d7efbf2053b748128a66c151c42a7e80aea64dd))


## v0.16.0 (2026-09-21)

### Features

- Add turbomole_ricc2 node for HF, MP2, CC2, and ADC(2)
  ([`882bcd7`](https://github.com/simstack/molecular_qm_turbomole/commit/882bcd71b8022d822e21edb674ce4cd08a716760))

### Refactoring

- Remove `prepend_tm_env` and related scripts, unify with `run_command`
  ([`010dbba`](https://github.com/simstack/molecular_qm_turbomole/commit/010dbbadc807052eaefe154d565e4bbd1c1e6319))

- Simplify ground-state and frequency script generation with `run_command`
  ([`d055188`](https://github.com/simstack/molecular_qm_turbomole/commit/d055188ea309deceaab2e3997e7c6347e078b42d))


## v0.15.0 (2026-09-08)

### Chores

- Update packages
  ([`e20ccd9`](https://github.com/simstack/molecular_qm_turbomole/commit/e20ccd96bd95120e48b730b16fd516efc0f64098))

### Features

- Persist hyperpols as an in-memory info file when it exists.
  ([`7132edb`](https://github.com/simstack/molecular_qm_turbomole/commit/7132edb0742e6095f4a9116162e920da46a0f871))


## v0.14.0 (2026-09-07)


## v0.13.0 (2026-09-07)

### Features

- Add hyperpolarizibility2 node for one m3/m5 opt and a method sweep
  ([`cfcb317`](https://github.com/simstack/molecular_qm_turbomole/commit/cfcb317c391a8e7a555d022659b9c5e55b5198ff))


## v0.12.0 (2026-09-07)


## v0.11.0 (2026-09-07)


## v0.10.0 (2026-09-07)

### Chores

- Enhance package upgrade script with lock syncing and git automation
  ([`05f9779`](https://github.com/simstack/molecular_qm_turbomole/commit/05f9779058a034c120607b28b070ba73f7b4cd98))

### Features

- Improve error handling and reporting in hyperpolarizibility runner
  ([`7abb65e`](https://github.com/simstack/molecular_qm_turbomole/commit/7abb65efe087faa98598def63213945486d5de9e))


## v0.9.0 (2026-09-05)


## v0.8.0 (2026-09-05)

### Chores

- Simplify active_dirs configuration by removing unused entries
  ([`48538fe`](https://github.com/simstack/molecular_qm_turbomole/commit/48538fe1294c02bb8cb7c3b62dc8b499372b6702))

- Update dependencies and add upgrade script
  ([`8b611d7`](https://github.com/simstack/molecular_qm_turbomole/commit/8b611d7c032efb20a814ce92ec823a3fcb53d830))

- Update simstack and molecular_qm_util references in pyproject.toml
  ([`7dfe18b`](https://github.com/simstack/molecular_qm_turbomole/commit/7dfe18b11f5f3628db6965aebe8d749a49567248))

### Features

- Add timing and heartbeat tracking for Turbomole subprocesses
  ([`1cde310`](https://github.com/simstack/molecular_qm_turbomole/commit/1cde310dd301d654764dd1e9c99566e32076483e))


## v0.7.0 (2026-08-23)

### Chores

- Enhance hyperpolarization dataset management and restore functionality
  ([`c2f4f1f`](https://github.com/simstack/molecular_qm_turbomole/commit/c2f4f1ff1b1997f34d7d9e17ec8d4efdaa76f455))

### Features

- Add functionality to collect Turbomole restart and info files
  ([`497664b`](https://github.com/simstack/molecular_qm_turbomole/commit/497664bc70a911066c6934d89e30f134e6c9416c))

### Refactoring

- Remove unused hyperpolarizability table and update dataset row construction
  ([`aff03ee`](https://github.com/simstack/molecular_qm_turbomole/commit/aff03ee568294a92becb333cd3b63c7c1a53efae))

- Rename DispersionCorrection to TurbomoleDispersionCorrection across models and tests
  ([`d08a619`](https://github.com/simstack/molecular_qm_turbomole/commit/d08a619427751a9e554de6635a0c2ea9f370cf1b))


## v0.6.0 (2026-08-22)

### Features

- Enhance hyperpolarization handling and dataset management
  ([`32df224`](https://github.com/simstack/molecular_qm_turbomole/commit/32df2243d0938f093ef824b187026307d53771d1))


## v0.5.0 (2026-08-22)

### Features

- Add openbabel-wheel dependency and enhance molecule handling
  ([`ad7a9f2`](https://github.com/simstack/molecular_qm_turbomole/commit/ad7a9f291aa9704d2ceece32459ae2e44f03a97b))


## v0.4.5 (2026-08-22)

### Bug Fixes

- Stop duplicating TURBOMOLE scripts in the Hatch wheel
  ([`e79f71b`](https://github.com/simstack/molecular_qm_turbomole/commit/e79f71bc554d7efe34c6d618a8fed959999fa746))

### Refactoring

- Update Turbomole input models and migration logic
  ([`353d1e2`](https://github.com/simstack/molecular_qm_turbomole/commit/353d1e295a239765c5a938148ddd4b490924df1a))


## v0.4.4 (2026-08-22)

### Bug Fixes

- Simplify label retrieval and enhance JSON schema for HyperPolarizationRecord
  ([`1f82b76`](https://github.com/simstack/molecular_qm_turbomole/commit/1f82b762624daa41176b2285e87a07eef6896503))

### Refactoring

- Enhance error handling and logging in hyperpolarizability workflow
  ([`7c4627f`](https://github.com/simstack/molecular_qm_turbomole/commit/7c4627f4461cecaebada19d115d6201a99d363f6))

- Update functional handling in TURBOMOLE input models
  ([`e4b58fe`](https://github.com/simstack/molecular_qm_turbomole/commit/e4b58fe986ed9e5e4e9efcf459c98a53f24d69c8))


## v0.4.3 (2026-08-22)

### Bug Fixes

- Introduce dispersion correction as a top-level model in TURBOMOLE input
  ([`0a4778e`](https://github.com/simstack/molecular_qm_turbomole/commit/0a4778ea663c010fddddab9aaf4dce9756ff8028))


## v0.4.2 (2026-08-22)

### Bug Fixes

- Update dispersion_correction field in HyperPolarizationRecord model
  ([`ed16bbe`](https://github.com/simstack/molecular_qm_turbomole/commit/ed16bbe4eecb7bcbcfba007c1b07b77b754f0f98))


## v0.4.1 (2026-08-22)

### Bug Fixes

- Improve optimization chunk handling in TURBOMOLE integration
  ([`11ccd72`](https://github.com/simstack/molecular_qm_turbomole/commit/11ccd72cc4c48172c4707d74a65f1004b034d9c2))


## v0.4.0 (2026-08-22)

### Features

- Enhance TURBOMOLE input model with SCF iteration limits and optimization cycles
  ([`29c4f58`](https://github.com/simstack/molecular_qm_turbomole/commit/29c4f58a4d2bc533f6c8ccdfd18f02388f83e47b))


## v0.3.0 (2026-08-22)


## v0.2.0 (2026-08-22)

### Features

- Introduce hyperpolarizability calculation framework
  ([`35cfedc`](https://github.com/simstack/molecular_qm_turbomole/commit/35cfedceabdbbb2b67906812f38181c649055ec3))


## v0.1.1 (2026-08-22)


## v0.1.0 (2026-08-22)

- Initial Release
