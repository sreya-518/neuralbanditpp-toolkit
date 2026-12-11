import importlib.util
from pathlib import Path

from ncb.checkpoints import acquire_slot


def test_queue_lends_idle_workers_and_enforces_global_cap(tmp_path):
    script = Path(__file__).resolve().parents[1] / "scripts/run_queue.py"
    spec = importlib.util.spec_from_file_location("queue_script", script)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    module.CONTROL = tmp_path
    jobs = {"first": (None, 7, None), "second": (None, 4, None)}
    (tmp_path / "first.remaining").write_text("2")
    (tmp_path / "second.remaining").write_text("50")
    module.redispatch(jobs)
    assert [int((tmp_path / f"{name}.limit").read_text()) for name in jobs] == [2, 9]
    held = [acquire_slot(tmp_path) for _ in range(11)]
    assert all(held) and acquire_slot(tmp_path) is None
    for handle in held:
        handle.close()
