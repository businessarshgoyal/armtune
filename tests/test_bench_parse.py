from armtune.bench import _assemble, _rows_from_output
from armtune.space import RunConfig


def _rows():
    return [
        {"n_prompt": 512, "n_gen": 0, "avg_ts": 250.5, "stddev_ts": 1.2,
         "model_size": 400 * 1024 * 1024, "model_n_params": 500_000_000,
         "build_commit": "abc123", "backend": "CPU"},
        {"n_prompt": 0, "n_gen": 128, "avg_ts": 45.7, "stddev_ts": 0.4,
         "model_size": 400 * 1024 * 1024, "model_n_params": 500_000_000,
         "build_commit": "abc123", "backend": "CPU"},
    ]


def test_assemble_splits_prefill_and_decode():
    res = _assemble(RunConfig(), _rows())
    assert res.ok
    assert res.pp_tps == 250.5
    assert res.tg_tps == 45.7
    assert res.build_commit == "abc123"
    assert round(res.model_size_mb) == 400


def test_assemble_marks_empty_as_failed():
    res = _assemble(RunConfig(), [])
    assert not res.ok
    assert res.error


def test_rows_from_output_handles_array_and_object():
    assert _rows_from_output("[]") == []
    assert _rows_from_output('{"a": 1}') == [{"a": 1}]
    assert len(_rows_from_output('[{"a":1},{"b":2}]')) == 2
    assert _rows_from_output("   ") == []
