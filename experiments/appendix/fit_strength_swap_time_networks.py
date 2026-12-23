"""Run the established two-parent generator and fitting protocol on untouched seeds."""
import sys
from contextlib import ExitStack
from pathlib import Path
from unittest.mock import patch

import two_parent_data as data
import swap_replication_design as original
from mixed_memory_data import digest, dump
from select_strength_swap_times import OUT, DESIGN, check_selected, read, utc


def run(stage):
    check_selected()
    with ExitStack() as patches:
        for module in (data,original):
            patches.enter_context(patch.object(module,"OUT",OUT))
            patches.enter_context(patch.object(module,"DESIGN",DESIGN))
        patches.enter_context(patch.object(original,"lock",check_selected))
        if stage=="generate":
            if not (OUT/"data_freeze.json").exists():
                if not (OUT/"generation_start.json").exists():
                    dump(OUT/"generation_start.json",dict(started_utc=utc(),schedule_sha256=digest(OUT/"schedule_freeze.json")))
                data.generate()
            stamp = read(OUT/"generation_start.json")
            assert stamp["schedule_sha256"] == digest(OUT/"schedule_freeze.json")
            assert read(OUT/"schedule_freeze.json")["frozen_utc"] <= stamp["started_utc"]
        elif stage=="oracle":
            original.verify_oracles()
        elif stage in ("train","predict"):
            import swap_replication_fit as fit
            patches.enter_context(patch.object(fit,"OUT",OUT))
            patches.enter_context(patch.object(fit,"DESIGN",DESIGN))
            patches.enter_context(patch.object(fit,"lock",check_selected))
            inputs = dict(schedule=digest(OUT/"schedule_freeze.json"),generation=digest(OUT/"data_freeze.json"),
                          runner=digest(Path(__file__)))
            metadata = OUT/"experiment_inputs.json"
            if metadata.exists():
                assert read(metadata)==inputs
            else:
                assert stage=="train"
                dump(metadata,inputs)
            (fit.train if stage=="train" else fit.predict)()
        else:
            raise ValueError(stage)


if __name__=="__main__":
    for stage in sys.argv[1:]:
        run(stage)
