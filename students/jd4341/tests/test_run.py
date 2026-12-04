from nb.run import collect_all, is_stale, load_result, make_job, merge, read_config, run_one


def test_results_made_with_other_hyperparameters_are_stale(tmp_path, covtype):
    hp = merge(read_config("base"), {"linucb": {"alpha": 0.1}})
    job = dict(make_job("test", "LinUCB", "LinUCB", "stationary", None, 100, 2000, hp),
               out=str(tmp_path / "LinUCB.npz"))
    run_one(job)
    arrays, meta = load_result(job["out"])
    assert len(arrays["correct"]) == 2 and meta["seed"] == 100
    assert not is_stale(job)
    assert is_stale(dict(job, hp=merge(hp, {"linucb": {"alpha": 0.5}})))
    assert not is_stale(dict(job, hp=merge(hp, {"cts": {"v": 1.0}, "gamma": 0.1})))
    assert is_stale(dict(job, T=4000))


def test_results_made_with_another_drift_are_stale(tmp_path, covtype):
    hp = read_config("base")
    gradual = {"kind": "gradual", "transition": 500}
    job = dict(make_job("test", "LinUCB", "LinUCB", "gradual", 1000, 100, 2000, hp, drift=gradual),
               out=str(tmp_path / "LinUCB.npz"))
    run_one(job)
    assert load_result(job["out"])[1]["drift"] == gradual and not is_stale(job)
    assert is_stale(dict(job, drift={"kind": "gradual", "transition": 250}))
    assert is_stale(dict(job, drift={})) and is_stale(dict(job, drift_every=500))


def test_collect_all_merges_the_seeds_of_each_method(tmp_path, monkeypatch, covtype):
    monkeypatch.setattr("nb.run.RESULTS", tmp_path)
    hp = read_config("base")
    for exp, seed in (("main", 0), ("main", 1), ("more_seeds", 5)):
        run_one(make_job(exp, "Random", "Random", "stationary", None, seed, 1000, hp))
    assert sorted(collect_all(["main", "more_seeds"])[("Random", "stationary")]) == [0, 1, 5]
