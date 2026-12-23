"""Check numerical reporting, portable protocol inputs and the publication index."""
import json
from pathlib import Path
import re
import subprocess
import sys

import pytest

from experiments.build_manuscript import SOURCE, figure_files
from experiments.fetch_data import DATASETS, _pinned_hashes
from experiments.run_suite import EXP_ROOT, GROUPS
from experiments.run_appendix import TASKS, commands, prepare
from experiments.table2 import comparisons
from experiments.reproduce_all import verify_all_design_locks_and_ledger

ROOT = SOURCE.parents[1]


def test_publication_assets_and_links():
    text = SOURCE.read_text(encoding="utf-8")
    assert text.count(r"\begin{table}") == 27
    abstract = "figures/Overview.png"
    assert f"]({abstract})" in (ROOT / "README.md").read_text(encoding="utf-8")
    assert figure_files() == [abstract] + [
        f"figures/Figure_{label}.pdf" for label in ["1", "2", *(f"S{i}" for i in range(1, 12))]
    ]
    previews = {"figures/Figure_1.png", "figures/Figure_2.png"}
    assets = {p.relative_to(ROOT).as_posix() for p in (ROOT / "figures").iterdir()
              if p.suffix in {".pdf", ".png", ".svg"}}
    assert assets == set(figure_files()) | previews
    index = (ROOT / "figures/README.md").read_text(encoding="utf-8")
    for name in figure_files():
        assert (ROOT / name).stat().st_size > 0
        assert Path(name).name in index
    for doc in ("README.md", "REPRODUCIBILITY.md", "figures/README.md"):
        path = ROOT / doc
        for link in re.findall(r"\]\(([^)]+)\)", path.read_text(encoding="utf-8")):
            if not link.startswith(("https://", "#")):
                assert (path.parent / link.split("#")[0]).exists(), link


def test_table_2_from_matched_archives():
    table = SOURCE.read_text(encoding="utf-8").split(r"\begin{table}")[2].split(r"\end{table}")[0]
    reported = re.findall(r"& (\d+\.\d{4}) & [^&\n]+ & (\d+\.\d{4})", table)
    actual = [(f"{x:.4f}", f"{y:.4f}") for _, x, _, y in comparisons(ROOT / "results")]
    assert len(reported) == 9
    assert actual == reported


def test_claim_sources_and_design_locks():
    assert verify_all_design_locks_and_ledger(ROOT / "results") == {
        "verified_design_locks": 13,
        "verified_claim_ledger_files": 19,
    }


def test_registered_experiments():
    for group in GROUPS.values():
        for script, _ in group:
            assert (EXP_ROOT / script).is_file()


def test_dataset_checksums():
    pins = json.loads((EXP_ROOT / "dataset_sha256.json").read_bytes())
    assert pins.keys() == DATASETS.keys()
    for key, spec in DATASETS.items():
        digests = _pinned_hashes(spec)
        assert bool(digests) == (key != "msn2")
        assert all(re.fullmatch("[a-f0-9]{64}", value) for value in digests.values())


def test_intervention_comparisons():
    archives = ROOT / "results/stage3"
    swap = json.loads((archives / "strength_swap_replication/scores.json").read_bytes())
    learned = swap["overall"]["learned_gw"]
    assert [round(100 * learned[k], 2) for k in ("repeat", "swap")] == [78.88, 97.43]
    timing = archives / "paired_time_certificate"
    selection = json.loads((timing / "selected_times.json").read_bytes())
    assert selection["progression"] == selection["free"] == [2, 6, 10, 14, 18]
    scores = json.loads((timing / "test_scores.json").read_bytes())
    row = next(r for r in scores["rows"] if r["model"] == "learned_gw")
    assert row["primary_gap"] == 0
    assert round(100 * row["secondary_gap"], 2) == 2.02


@pytest.mark.parametrize("task", TASKS)
def test_appendix_inputs_and_commands(tmp_path, task):
    prepare(tmp_path, task)
    for command in commands(task):
        assert (tmp_path / "scripts" / (command.split()[0] + ".py")).is_file()
    checks = {
        "buffer": "import neural_rate_buffer as b; b.lock(True)",
        "occupancy": "import neural_rate_pulse_data as p; p.lock(True)",
        "timing": "import swap_replication_design as s; s.lock(); import evaluate_paired_time_certificate",
        "yeast": "import msn2_six_promoter_rates as y; y.lock(); y.ref.prev.parent_check()",
    }
    if task in checks:
        subprocess.run([sys.executable, "-X", "utf8", "-c", checks[task]],
                       cwd=tmp_path / "scripts", check=True)
