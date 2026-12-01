import logging

from molecular_qm_turbomole.lib.parallel import turbomole_parallel_env
import os
import time
from datetime import datetime
from pathlib import Path
from typing import Optional

from molecular_qm_models.molecule import Molecule, MoleculeList
from molecular_qm_models.qm_result import QMResult
from molecular_qm_turbomole.lib.control_utils import append_control_groups
from molecular_qm_turbomole.lib.opt_artifacts import (
    OPT_CHART_INTERVAL,
    OptimizationChartTracker,
    inspect_geometry_optimization,
)
from molecular_qm_turbomole.lib.opt_watchdog import WATCHDOG_SIDECAR
from molecular_qm_turbomole.lib.optimization_timing import attach_optimizer_timings
from molecular_qm_turbomole.lib.process_heartbeat import ProcessHeartbeat
from molecular_qm_turbomole.lib.request_validation import (
    validate_dispersion_parametrization,
    validate_molecule_geometry,
)
from molecular_qm_turbomole.lib.hyperpol import (
    apply_hyperpolarizability_control,
    hyperpolarizability_requested,
    hyperpolarizability_wavelength_nm,
    parse_hyperpolarizability_table,
    validate_hyperpolarizability_request,
    verify_dynamic_hyperpols_output,
)
from molecular_qm_turbomole.lib.input_writer import (
    TurbomoleInputWriter,
)
from molecular_qm_turbomole.lib.output_parser import (
    TurbomoleOutputParser,
    parse_turbomole_orbital_energies,
    require_converged_ground_state,
    require_turbomole_normal_termination,
    write_final_geometry_xyz,
)
from molecular_qm_turbomole.models.turbomole_input import (
    TurbomoleQMInput2,
    validate_turbomole2_method,
)
from simstack.core.context import context
from simstack.core.definitions import TaskStatus
from simstack.core.node import node
from simstack.core.simstack_result import SimstackResult
from simstack.models import Parameters
from simstack.models.files import FileStack
from simstack.models.parameters import SlurmParameters

logger = logging.getLogger("Turbomole2Node")

_OUTPUT_TAIL = 2000
HEARTBEAT_LOG = "heartbeat.log"
HEARTBEAT_INTERVAL_S = 1800.0


def _runner_output_tail(node_runner, limit: int = _OUTPUT_TAIL) -> str:
    for attr in ("last_stderr", "last_stdout"):
        text = str(getattr(node_runner, attr, "") or "").strip()
        if text:
            return text[-limit:]
    return ""


def _with_runner_output(node_runner, message: str) -> str:
    sidecar = Path(WATCHDOG_SIDECAR)
    if sidecar.is_file():
        watchdog = sidecar.read_text(encoding="utf-8", errors="replace").strip()
        if watchdog and watchdog not in message:
            message = f"{message} {watchdog}"
    tail = _runner_output_tail(node_runner)
    if tail and tail not in message:
        return f"{message}\n{tail}"
    return message


def _fail(node_runner, message: str) -> None:
    """Mark the node failed and raise so Simstack stores the message on the registry."""
    node_runner.fail(message)
    raise RuntimeError(message)


def _process_cpu_seconds() -> float:
    times = os.times()
    return float(times.user + times.system + times.children_user + times.children_system)


def _append_node_runner_log(message) -> None:
    """Append one node_runner.log line and flush it to disk."""
    if message is None or not str(message).strip():
        raise ValueError("message is required")
    text = str(message)
    line = text if text.endswith("\n") else text + "\n"
    path = Path("node_runner.log")
    with path.open("a", encoding="utf-8") as handle:
        handle.write(line)
        handle.flush()
        os.fsync(handle.fileno())


def _run_monitored_subprocess(
    node_runner, name, prefix, kwargs, command="run_command"
):
    """Run a TURBOMOLE command with heartbeat progress lines and wall/CPU timing."""
    task_id = ""
    if kwargs:
        task_id = str(kwargs.get("task_id") or getattr(node_runner, "task_id", "") or "")
    heartbeat = ProcessHeartbeat(
        HEARTBEAT_LOG,
        prefix,
        interval_s=HEARTBEAT_INTERVAL_S,
        task_id=task_id,
        extra_paths=[f"{name}.log", "node_runner.log"],
    )
    stamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    start_msg = f"{stamp} Starting {prefix}"
    node_runner.info(start_msg)
    log = getattr(node_runner, "log", None)
    if callable(log):
        log(start_msg)
    heartbeat.start()
    wall_start = time.monotonic()
    cpu_start = _process_cpu_seconds()
    try:
        ok = context.resource_config.run(
            "turbomole",
            node_runner=node_runner,
            command=command,
            name=name,
            env=turbomole_parallel_env(kwargs, node_runner),
        )
    finally:
        wall_s = time.monotonic() - wall_start
        cpu_s = _process_cpu_seconds() - cpu_start
        heartbeat.stop()
    return ok, wall_s, cpu_s

# Slurm treats --ntasks and --ntasks-per-node as mutually exclusive, and
# simstack's resource-assignment validation rejects both being set on a
# slurm-queue node. Keep only tasks_per_node: 1 node x 8 slots.
slurm_parameters = SlurmParameters(
    nodes=1,
    tasks_per_node=8,
    cpus_per_task=1,
    mem="2G",
    time="0:10:00",
)

parameters = Parameters(
    resource="int-nano",
    queue="slurm-queue",
    slurm_parameters=slurm_parameters,
    force_rerun=True,
)

TURBOMOLE_RESTART_FILES = (
    "control",
    "coord",
    "basis",
    "auxbasis",
    "mos",
    "alpha",
    "beta",
    "energy",
    "gradient",
    "hessapprox",
    "hessian",
    "optinfo",
    "optcontrol",
    "final_geometry.xyz",
)

OUTPUT_FILES = TURBOMOLE_RESTART_FILES

TURBOMOLE_INFO_STATIC_FILES = (
    "define.inp",
    "define.out",
    "turbomole_define.log",
    "turbomole_response.log",
    "turbomole_exe.log",
    "jobex.out",
    "job.start",
    "job.last",
    "not.converged",
    "GEO_OPT_FAILED",
    "GEO_OPT_CONVERGED",
    "GEO_OPT_RUNNING",
    "statistics",
    "ridft.out",
    "dscf.out",
    "aoforce.out",
    "vibspectrum",
    "escf.out",
    "ricc2.out",
    "dscf_problem",
    "hyperpols",
    "node_runner.log",
    HEARTBEAT_LOG,
    WATCHDOG_SIDECAR,
)

TURBOMOLE_INFO_PATTERNS = (
    "job.*",
    "turbomole_*.log",
    "turbomole_exe*.log",
    "GEO_OPT_*",
)


def _validate_request(qm_input: TurbomoleQMInput2) -> None:
    validate_turbomole2_method(qm_input)
    validate_molecule_geometry(qm_input)
    validate_dispersion_parametrization(qm_input)
    validate_hyperpolarizability_request(qm_input)


def _collect_output_files() -> list[str]:
    return [name for name in OUTPUT_FILES if Path(name).exists()]


def _append_artifact_file(
    node_runner, path: Path, *, in_memory: bool, info_only: bool = False, attach: bool = True
):
    if node_runner is None:
        raise ValueError("node_runner is required")
    if path is None:
        raise ValueError("path is required")
    path = Path(path)
    if not path.is_file():
        return None
    names = set()
    for fs in list(getattr(node_runner, "files", None) or []) + list(
        getattr(node_runner, "info_files", None) or []
    ):
        name = getattr(fs, "name", None)
        if name:
            names.add(name)
    if attach and path.name in names:
        return None
    if not hasattr(node_runner, "files") or node_runner.files is None:
        node_runner.files = []
    if not hasattr(node_runner, "info_files") or node_runner.info_files is None:
        node_runner.info_files = []
    task_id = getattr(node_runner, "task_id", "") or ""
    file_stack = FileStack.from_local_file(
        str(path),
        in_memory=in_memory,
        is_hashable=True,
        secure_source=True,
        task_id=task_id,
    )
    if not attach:
        return file_stack
    if not info_only:
        node_runner.files.append(file_stack)
    else:
        node_runner.info_files.append(file_stack)
    dest = "info_files" if info_only else "files"
    node_runner.info(f"Added {path.name} to {dest} (in_memory={in_memory})")
    return file_stack


async def _collect_turbomole_restart_files(
    node_runner, qm_result: Optional[QMResult] = None
) -> None:
    """Attach restart files to QMResult.files, or to node_runner.files when the run has no result."""
    already_result = (
        {getattr(fs, "name", None) for fs in getattr(qm_result, "files", []) or []}
        if qm_result is not None
        else set()
    )

    for fname in TURBOMOLE_RESTART_FILES:
        try:
            if qm_result is not None and fname in already_result:
                continue
            file_stack = _append_artifact_file(
                node_runner,
                Path(fname),
                in_memory=False,
                info_only=False,
                attach=qm_result is None,
            )
            if file_stack is None:
                continue
            try:
                if context.db is not None:
                    await context.db.save(file_stack)
            except Exception:
                pass
            if qm_result is not None:
                qm_result.files.append(file_stack)
                already_result.add(fname)
                node_runner.info(f"Added {fname} to QMResult.files")
        except Exception as e:
            node_runner.warning(f"Failed to attach Turbomole restart file {fname}: {e}")


def _collect_turbomole_info_files(node_runner) -> None:
    """Attach Turbomole info files (job.last, all job.* files, logs, markers) to node_runner.info_files."""
    restart_names = set(TURBOMOLE_RESTART_FILES)

    matched_files = set()
    for fname in TURBOMOLE_INFO_STATIC_FILES:
        p = Path(fname)
        if p.is_file():
            matched_files.add(p)

    for pattern in TURBOMOLE_INFO_PATTERNS:
        for p in Path(".").glob(pattern):
            if p.is_file():
                matched_files.add(p)

    for p in sorted(matched_files, key=lambda path: (path.name == "node_runner.log", str(path.name))):
        fname = p.name
        if fname in restart_names:
            continue
        try:
            _append_artifact_file(
                node_runner,
                p,
                in_memory=fname in {"hyperpols", "node_runner.log"},
                info_only=True,
            )
        except Exception as e:
            node_runner.warning(f"Failed to attach Turbomole info file {fname}: {e}")


async def _run_optimization_chunks(qm_input: TurbomoleQMInput2, node_runner, kwargs: dict):
    tracker = OptimizationChartTracker(kwargs, qm_input=qm_input)
    tracker.log_timeout_budget()
    last_cycles = 0
    last_energy_step = 0
    converged = False
    max_opt_cycles = int(qm_input.max_opt_cycles)
    opt_wall_start = time.monotonic()
    opt_cpu_start = _process_cpu_seconds()
    try:
        while last_cycles < max_opt_cycles:
            chunk = min(OPT_CHART_INTERVAL, max_opt_cycles - last_cycles)
            Path("turbomole_opt_cycles").write_text(str(int(chunk)), encoding="utf-8")
            Path("turbomole_gradients").unlink(missing_ok=True)
            chunk_end = last_cycles + chunk
            subprocess_name = f"turbomole_exe_c{chunk_end:03d}"
            node_runner.info(
                f"Running jobex chunk cycles {last_cycles + 1}-{chunk_end} "
                f"(max {max_opt_cycles}, timeout {tracker.iteration_timeout:g}s)."
            )
            tracker.start_iter_timer(last_cycles + 1)
            try:
                ok, wall_s, cpu_s = _run_monitored_subprocess(
                    node_runner,
                    subprocess_name,
                    f"jobex chunk cycles {last_cycles + 1}-{chunk_end}",
                    kwargs,
                )
            finally:
                tracker.cancel_iter_timer()
            tracker.raise_if_iteration_timed_out(wall_s)
            tracker.update_from_directory(".")
            tracker.record_iteration(wall_s, cpu_s)
            tracker.raise_if_energy_oscillating()
            status, error = inspect_geometry_optimization(".")
            # Persist as soon as the chunk subprocess returns. Do not use
            # energy-file length as the cycle counter: jobex `-c 10` often
            # leaves 11 energy records (initial SCF + 10 opt cycles).
            await tracker.maybe_flush(force=True)
            await tracker.maybe_snapshot(qm_input, TURBOMOLE_RESTART_FILES)
            if tracker.latest_step:
                node_runner.info(
                    f"Wrote optimization chart artifacts after jobex cycles "
                    f"{last_cycles + 1}-{chunk_end} "
                    f"({tracker.latest_step} energy record(s))."
                )

            if status == "converged":
                node_runner.info("Geometry optimization converged.")
                converged = True
                break
            if status == "failed":
                raise RuntimeError(
                    _with_runner_output(
                        node_runner, f"Geometry optimization failed: {error}"
                    )
                )
            if not ok and status != "continue":
                raise RuntimeError(
                    _with_runner_output(
                        node_runner,
                        f"Turbomole ground-state calculation failed. Check {subprocess_name}.log.",
                    )
                )

            new_energy_step = tracker.latest_step
            if new_energy_step <= last_energy_step:
                raise RuntimeError(
                    _with_runner_output(
                        node_runner,
                        "jobex made no progress; energy file did not gain a new cycle.",
                    )
                )
            last_energy_step = new_energy_step
            last_cycles += chunk
        if not converged:
            raise RuntimeError(
                f"Structure optimization did not converge in {max_opt_cycles} cycles."
            )
    finally:
        tracker.cancel_iter_timer()
        tracker.opt_wall_s = time.monotonic() - opt_wall_start
        tracker.opt_cpu_s = _process_cpu_seconds() - opt_cpu_start
        try:
            tracker.update_from_directory(".")
            await tracker.maybe_flush(force=True)
        except Exception as exc:
            node_runner.warning(f"Failed to store optimization charts: {exc}")
        attach_optimizer_timings(node_runner, tracker)
    return tracker


async def _run_ground_state(qm_input: TurbomoleQMInput2, node_runner, kwargs: dict):
    if qm_input.optimization:
        tracker = await _run_optimization_chunks(qm_input, node_runner, kwargs)
        if qm_input.frequencies:
            ok, freq_wall_s, freq_cpu_s = _run_monitored_subprocess(
                node_runner,
                "turbomole_aoforce",
                "Frequency/aoforce calculation",
                kwargs,
                command="aoforce_command",
            )
            attach_optimizer_timings(
                node_runner,
                tracker,
                freq_wall_s=freq_wall_s,
                freq_cpu_s=freq_cpu_s,
            )
            if not ok:
                raise RuntimeError(
                    _with_runner_output(
                        node_runner,
                        "Turbomole frequency calculation failed. Check turbomole_aoforce.log.",
                    )
                )
        return tracker

    Path("turbomole_opt_cycles").unlink(missing_ok=True)
    if qm_input.gradients:
        Path("turbomole_gradients").write_text("1", encoding="utf-8")
    else:
        Path("turbomole_gradients").unlink(missing_ok=True)
    ok, _, _ = _run_monitored_subprocess(
        node_runner,
        "turbomole_exe",
        "TURBOMOLE ground-state calculation",
        kwargs,
    )
    if not ok:
        raise RuntimeError(
            _with_runner_output(
                node_runner,
                "Turbomole ground-state calculation failed. Check turbomole_exe.log.",
            )
        )
    if qm_input.frequencies:
        ok, freq_wall_s, freq_cpu_s = _run_monitored_subprocess(
            node_runner,
            "turbomole_aoforce",
            "Frequency/aoforce calculation",
            kwargs,
            command="aoforce_command",
        )
        attach_optimizer_timings(
            node_runner, None, freq_wall_s=freq_wall_s, freq_cpu_s=freq_cpu_s
        )
        if not ok:
            raise RuntimeError(
                _with_runner_output(
                    node_runner,
                    "Turbomole frequency calculation failed. Check turbomole_aoforce.log.",
                )
            )
    return None


@node(parameters=parameters)
async def turbomole2(qm_input: TurbomoleQMInput2, **kwargs) -> SimstackResult:
    """
    TURBOMOLE node for single-point, geometry optimization, and first hyperpolarizability (beta).

    ``define``, the ground-state calculation, ``aoforce``, and ``escf`` are
    launched with ``ResourceConfig.run("turbomole")`` from
    ``[<resource>.program.turbomole]`` (``define_command``, ``run_command``,
    ``aoforce_command``, ``escf_command``). Optimization chunks write
    ``turbomole_opt_cycles``; single-point gradient jobs write
    ``turbomole_gradients`` so ``run_command`` can select jobex vs ridft.

    Parameters:
        qm_input (TurbomoleQMInput2): Calculation settings and molecule.

    SimstackResult:
        result (QMResult): Final state energies, final molecule, HOMO/LUMO,
            orbital energies, convergence status, and restart files.
        info_files (List[FileStack]): Logs and diagnostics that exist on disk,
            including node_runner.log. Returned on success and on failure.
        hyperpolarizability (SimpleTable): Frequency-pair beta_zzz in 10^-30 esu (z-dipole frame).
        optimization_timing (SimpleTable): Per-chunk and summary wall/CPU times.
            Frequency jobs add a separate ``frequencies`` row.
    """
    node_runner = kwargs["node_runner"]
    original_info = node_runner.info

    def info(msg):
        original_info(msg)
        _append_node_runner_log(msg)

    node_runner.info = info
    qm_result = None
    failure_message = None
    try:
        enter_scratch = getattr(node_runner, "enter_scratch", None)
        if callable(enter_scratch):
            enter_scratch("turbomole2")
        node_runner.info("Starting turbomole2 calculation")
        node_runner.info(
            "Request summary: "
            f"optimization={qm_input.optimization}, "
            f"gradients={qm_input.gradients}, "
            f"basis={qm_input.basis_set.basis_set}, "
            f"functional={qm_input.functional.keyword()}, "
            f"dispersion={qm_input.dispersion_enum().value}, "
            f"gridsize={qm_input.gridsize}, "
            f"scfconv={qm_input.scfconv}, "
            f"scfiterlimit={qm_input.scfiterlimit}, "
            f"max_opt_cycles={qm_input.max_opt_cycles}, "
            f"frequencies={qm_input.frequencies}, "
            f"hyperpolarizability={qm_input.hyperpolarizability.value}, "
            f"hyperpol_frequency_nm={hyperpolarizability_wavelength_nm(qm_input):.10g}, "
            f"solvent_mode={qm_input.solvent_mode.value}, "
            f"solvent={qm_input.solvent}"
        )
        try:
            _validate_request(qm_input)
        except Exception as exc:
            _fail(node_runner, f"Invalid TURBOMOLE input settings: {exc}")

        writer = TurbomoleInputWriter(qm_input)
        try:
            writer.write_files()
            node_runner.info("Input files generated")
        except Exception as exc:
            _fail(node_runner, f"Error creating Turbomole input files: {exc}")

        ok = context.resource_config.run(
            "turbomole",
            node_runner=node_runner,
            command="define_command",
            name="turbomole_define",
            env=turbomole_parallel_env(kwargs, node_runner),
        )
        if not ok:
            raise RuntimeError("Execution of Turbomole define failed")
        if not Path("./control").exists():
            raise RuntimeError(
                "Turbomole define produced no 'control' file. Check turbomole_define.log."
            )

        if qm_input.control_groups:
            appended = append_control_groups("control", qm_input.control_groups)
            node_runner.info(
                "Appended control_groups: "
                + ", ".join(group[0].split()[0] for group in appended)
            )

        cosmo_group = writer.apply_cosmo_control("control")
        if cosmo_group:
            node_runner.info("Configured TURBOMOLE COSMO: " + " ".join(cosmo_group))

        tracker = await _run_ground_state(qm_input, node_runner, kwargs)
        require_converged_ground_state(".", optimization=qm_input.optimization)

        if hyperpolarizability_requested(qm_input):
            wavelength_nm = hyperpolarizability_wavelength_nm(qm_input)
            apply_hyperpolarizability_control(qm_input)
            node_runner.info(
                "Launching TURBOMOLE escf hyperpolarizability response step "
                f"(mode={qm_input.hyperpolarizability.value}, lambda_nm={wavelength_nm:.10g})."
            )
            ok, _, _ = _run_monitored_subprocess(
                node_runner,
                "turbomole_response",
                "TURBOMOLE hyperpolarizability (escf)",
                kwargs,
                command="escf_command",
            )
            if not ok:
                raise RuntimeError(
                    "Turbomole hyperpolarizability step failed. Check turbomole_response.log and escf.out."
                )
            require_turbomole_normal_termination("escf.out", "escf")
            verify_dynamic_hyperpols_output(qm_input)
            hyperpol_table = parse_hyperpolarizability_table()
            if hyperpol_table is not None:
                node_runner.hyperpolarizability = hyperpol_table
                node_runner.info(
                    f"Parsed hyperpolarizability SimpleTable with {len(hyperpol_table.row)} frequency pair(s)."
                )
            else:
                node_runner.warning(
                    "escf produced hyperpols but no beta_zzz frequency pairs could be parsed."
                )

        if not Path("./control").exists():
            raise RuntimeError("Turbomole run produced no 'control' file.")
        if not (
            Path("./energy").exists()
            or Path("./ridft.out").exists()
            or Path("./dscf.out").exists()
            or Path("./job.last").exists()
            or Path("./hyperpols").exists()
            or Path("./vibspectrum").exists()
            or Path("./aoforce.out").exists()
        ):
            raise RuntimeError(
                "Turbomole run finished but key outputs are missing "
                "(energy/ridft.out/dscf.out/job.last/hyperpols/vibspectrum)."
            )

        node_runner.info("Parsing output files")
        tout = TurbomoleOutputParser(directory=".", node_runner=node_runner)
        tout.parse()

        if tout.final_energy is None:
            _fail(node_runner, "Failed to parse energy from Turbomole output")

        geometry = tout.final_structure if tout.final_structure is not None else qm_input.molecule
        if geometry is None:
            raise ValueError("TURBOMOLE finished without a final molecule")
        final_molecule = Molecule.from_molecule(geometry)
        if (
            tout.final_structure is not None
            and qm_input.molecule is not None
        ):
            if final_molecule.smiles is None and qm_input.molecule.smiles is not None:
                final_molecule.smiles = qm_input.molecule.smiles
            if final_molecule.formula is None and qm_input.molecule.formula is not None:
                final_molecule.formula = qm_input.molecule.formula
        if context.db is not None:
            try:
                saved_molecule = await context.db.save(final_molecule)
                if isinstance(saved_molecule, Molecule):
                    final_molecule = saved_molecule
            except Exception as exc:
                node_runner.warning(f"Failed to save final molecule: {exc}")

        molecule_list = MoleculeList()
        if qm_input.optimization:
            molecule_list.add_molecule(final_molecule)

        written_xyz = write_final_geometry_xyz(final_molecule)
        if written_xyz is not None:
            node_runner.info(f"Wrote final geometry XYZ file: {written_xyz}")

        if not tout.energies:
            raise ValueError("TURBOMOLE finished without a final state energy")
        qm_result = QMResult(
            scf_converged=tout.properly_terminated,
            final_energy=tout.final_energy,
            energies=tout.energies,
            final_structure=final_molecule,
            structures=molecule_list,
            vibrational_frequencies=tout.vibrational_frequencies,
            task_status=TaskStatus.COMPLETED,
        )
        node_runner.result = qm_result
        orbital_df = parse_turbomole_orbital_energies(".")
        if orbital_df is None:
            raise ValueError(
                "TURBOMOLE did not write orbital eigenvalues (mos, alpha, or beta)."
            )
        qm_result.set_values_from_orbital_energies_dataframe(orbital_df)
        if qm_result.HOMO_value_eV is None or qm_result.LUMO_value_eV is None:
            raise ValueError("Failed to determine HOMO/LUMO from TURBOMOLE orbitals")
        if (
            qm_result.orbital_energies_table_eV is None
            or qm_result.orbital_energies_hartree is None
        ):
            raise ValueError("Failed to build TURBOMOLE orbital energy tables")
        node_runner.info(
            f"turbomole2 completed successfully with energy: {tout.final_energy}, "
            f"HOMO={qm_result.HOMO_value_eV} eV, LUMO={qm_result.LUMO_value_eV} eV"
        )
    except Exception as exc:
        failure_message = _with_runner_output(
            node_runner, f"Turbomole calculation failed: {exc}"
        )
        _append_node_runner_log(failure_message)
    finally:
        await _collect_turbomole_restart_files(node_runner, qm_result)
        _collect_turbomole_info_files(node_runner)
        leave_scratch = getattr(node_runner, "leave_scratch", None)
        if callable(leave_scratch):
            leave_scratch()
    if failure_message is not None:
        _fail(node_runner, failure_message)
    return node_runner.succeed()
