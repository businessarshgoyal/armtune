from armtune.space import BenchResult, RunConfig, default_thread_choices


def test_thread_choices_small():
    assert default_thread_choices(1) == [1]
    assert default_thread_choices(2) == [1, 2]


def test_thread_choices_larger():
    choices = default_thread_choices(8)
    assert 8 in choices
    assert 4 in choices
    assert 7 in choices
    assert choices == sorted(choices)


def test_runconfig_key_is_hashable_and_stable():
    a = RunConfig(build="arm", quant="Q4_0", threads=4)
    b = RunConfig(build="arm", quant="Q4_0", threads=4)
    assert a.key() == b.key()
    assert len({a.key(), b.key()}) == 1


def test_describe_contains_knobs():
    text = RunConfig(build="arm", quant="Q4_0", threads=4, flash_attn=True).describe()
    assert "arm/Q4_0" in text
    assert "t=4" in text
    assert "fa=on" in text


def test_score_objectives():
    r = BenchResult(config=RunConfig(), pp_tps=100.0, tg_tps=40.0)
    assert r.score("latency") == 40.0
    assert r.score("throughput") == 70.0
    assert 40.0 < r.score("balanced") < 70.0


def test_failed_result_scores_negative_infinity():
    r = BenchResult(config=RunConfig(), ok=False)
    assert r.score("latency") == float("-inf")
