"""Run the original appendix protocols in isolated directories.

Each process uses the original relative layout, design files and seed lists.
Output is independent of the reference archives, even after an interrupted run.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "experiments" / "appendix"
ARCHIVE = ROOT / "results" / "stage3"
TASKS = ("occupancy", "buffer", "multiscale", "oscillator", "swap", "timing", "single", "yeast")


def models(folder):
    return json.loads((ARCHIVE / folder / "design.json").read_bytes())["models"]


def commands(task):
    if task in ("multiscale", "oscillator"):
        name = "multiscale_gw" if task == "multiscale" else "mixed_memory"
        yield f"{name}_data"
        yield f"{name}_fit train"
        yield f"{name}_fit predict"
        yield f"{name}_score"
    elif task == "occupancy":
        yield "neural_rate_pulse_data"
        for model in models("neural_rate_pulse"):
            yield f"neural_rate_pulse_fit {model}"
        yield "neural_rate_pulse_score predict score"
    elif task == "buffer":
        yield "neural_rate_buffer prepare"
        for model in models("neural_rate_pulse"):
            yield f"neural_rate_buffer fit {model}"
        yield "neural_rate_buffer evaluate"
    elif task in ("swap", "timing"):
        yield "swap_replication_design generate"
        yield "swap_replication_design oracle"
        yield "swap_replication_fit train"
        yield "swap_replication_fit predict"
        yield "swap_replication_score"
        if task == "timing":
            yield "select_strength_swap_times select"
            yield "select_correlated_times select"
            yield "select_paired_time_policies select"
            yield "select_paired_time_policies generate oracle train predict"
            yield "certify_paired_time_policies"
            yield "evaluate_paired_time_certificate"
    elif task == "single":
        yield "msn2_pulse_data prepare"
        yield "fit_msn2_pulse lock"
        for model in models("neural_rate_msn2_transfer"):
            yield f"fit_msn2_pulse {model}"
        yield "fit_msn2_pulse seal"
        yield "score_msn2_pulse"
    elif task == "yeast":
        yield "msn2_memory_reset"
        for step in ("calibrate", "predict", "score"):
            yield f"msn2_rtn2_constant_rates {step}"
        for name in ("msn2_rtn2_switch_neural", "msn2_rtn2_rate_inputs", "msn2_six_promoter_rates"):
            yield f"{name} lock"
            option = "--model " if name == "msn2_six_promoter_rates" else ""
            for model in models(name):
                yield f"{name} fit {option}{model}"
            yield f"{name} predict"
            yield f"{name} score"


def copy_input(source: Path, target: Path):
    """Restore the original serialization of files covered by historical hashes."""
    target.parent.mkdir(parents=True, exist_ok=True)
    if source.suffix == ".npz":
        shutil.copyfile(source, target)
    else:
        # The designs and Python sources were LF. Windows wrote the JSON receipts.
        ending = "\n" if source.suffix == ".py" or source.name == "design.json" else "\r\n"
        target.write_text(source.read_text(encoding="utf-8"), encoding="utf-8", newline=ending)


def prepare(work: Path, task: str):
    stage = work / "results" / "stage3"
    for script in SOURCE.glob("*.py"):
        if script.name != "phase_type.py":
            copy_input(script, work / "scripts" / script.name)
    # The original training receipts hash the phase-state helper at this path.
    copy_input(SOURCE / "phase_type.py", work / "src/nonmarkov/phase_type.py")
    for path in ARCHIVE.glob("*/design.json"):
        copy_input(path, stage / path.relative_to(ARCHIVE))
    inputs = SOURCE / "inputs"
    for path in inputs.glob("*/*"):
        copy_input(path, stage / path.relative_to(inputs))
    if task == "timing":
        rel = Path("paired_time_certificate/positive_control_design.json")
        copy_input(ARCHIVE / rel, stage / rel)
    if task in ("occupancy", "buffer"):
        for file in ("primary_identity.json", "selected_times.json", "schedule_freeze.json"):
            rel = Path("paired_time_certificate") / file
            copy_input(ARCHIVE / rel, stage / rel)
        if task == "buffer":
            rel = Path("neural_rate_pulse/lock.json")
            copy_input(ARCHIVE / rel, stage / rel)
    if task == "single":
        rel = Path("neural_rate_msn2_transfer/inputs.json")
        copy_input(ARCHIVE / rel, stage / rel)
    if task == "yeast":
        # These ablations deliberately freeze the single-pulse fits and repeated
        # drivers. Only their inputs, weights and provenance come from the archive.
        for folder in ("neural_rate_msn2_transfer", "msn2_repeated_pulses"):
            for file in (ARCHIVE / folder).iterdir():
                if file.suffix in (".npz", ".json"):
                    copy_input(file, stage / folder / file.name)
        for folder in ("msn2_rtn2_rate_inputs", "msn2_rtn2_switch_neural", "msn2_six_promoter_rates"):
            rel = Path(folder) / "lock.json"
            copy_input(ARCHIVE / rel, stage / rel)


def copy_yeast_data(work: Path, task: str):
    stage = work / "results/stage3"
    raw = Path(os.environ.get("MEMDYN_DATA_DIR", ROOT / "data/raw")) / "msn2"
    folder = "neural_rate_msn2_transfer" if task == "single" else "msn2_repeated_pulses"
    names = json.loads((stage / folder / "inputs.json").read_bytes())
    dest = work / "data/raw" / ("msn2_pulse_transfer" if task == "single" else folder)
    dest.mkdir(parents=True, exist_ok=True)
    for name in names:
        if not (raw / name).is_file():
            raise FileNotFoundError(f"Missing {raw / name}. See REPRODUCIBILITY.md for msn2.")
        shutil.copyfile(raw / name, dest / name)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("task", choices=TASKS)
    parser.add_argument("--dry-run", action="store_true", help="List steps without creating files")
    args = parser.parse_args()
    if not __debug__:
        parser.error("Run without -O so that the protocol checks remain active.")
    if not args.dry_run:
        output = ROOT / "output/appendix"
        output.mkdir(parents=True, exist_ok=True)
        work = Path(tempfile.mkdtemp(prefix=args.task + "-", dir=output))
        print(f"Run directory: {work}", flush=True)
        prepare(work, args.task)
        if args.task in ("single", "yeast"):
            copy_yeast_data(work, args.task)
    for command in commands(args.task):
        script, *arguments = command.split()
        print(f"  {command}", flush=True)
        if not args.dry_run:
            subprocess.run(
                [sys.executable, "-X", "utf8", f"scripts/{script}.py", *arguments],
                cwd=work, check=True,
            )


if __name__ == "__main__":
    main()
