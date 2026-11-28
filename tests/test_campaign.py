"""Tests de la campagne : un dossier par run, reprise, protocole, regroupement, mêmes graines d'éval."""
import copy
import csv
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import pytest

from cyberdef.campaign import (ALL_CODES, EVAL_COLS, TRAIN_COLS, build_jobs, collect, is_done, load_protocol,
                               protocol_hash, run_dir, run_one)

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


@pytest.fixture
def proto():
    p = load_protocol(os.path.join(ROOT, "configs", "protocol.json"))
    p = copy.deepcopy(p)
    p["dqn"].update(n_episodes=4, hidden_sizes=[16, 16], batch_size=8, buffer_size=300, learning_starts=16,
                    target_update_every=10, eps_decay_steps=100, per_beta_steps=100)
    p["evaluation"]["n_episodes"] = 3
    return p


def test_real_protocol_is_the_frozen_design():
    p = load_protocol(os.path.join(ROOT, "configs", "protocol.json"))
    assert p["seeds"] == [0, 1, 2, 3, 4] and p["noise_levels"] == ["low", "medium", "high"]
    assert p["dqn"]["n_episodes"] == 3000 and p["evaluation"]["eval_seed_base"] == 200000
    assert p["evaluation"]["n_episodes"] == 100 and p["evaluation"]["epsilon"] == 0.0
    jobs = build_jobs(p)
    assert len(jobs) == 8 * 3 * 5 == len(set(jobs))


def test_jobs_are_seed_major_so_interruption_keeps_the_ablation_balanced(proto):
    jobs = build_jobs(proto)
    assert [j[2] for j in jobs[:24]] == [0] * 24          # d'abord TOUT pour la graine 0
    assert {j[1] for j in jobs[:3 * 8]} == set(ALL_CODES)


def test_protocol_hash_changes_when_a_hyperparameter_changes(proto):
    h = protocol_hash(proto)
    p2 = copy.deepcopy(proto)
    p2["dqn"]["gamma"] = 0.99
    assert protocol_hash(p2) != h and protocol_hash(copy.deepcopy(proto)) == h


def test_overlapping_train_and_eval_seeds_are_rejected(tmp_path):
    bad = json.load(open(os.path.join(ROOT, "configs", "protocol.json")))
    bad["env_seed_stride"] = 100_000
    path = tmp_path / "p.json"
    path.write_text(json.dumps(bad))
    with pytest.raises(ValueError):
        load_protocol(str(path))


def test_run_writes_complete_folder_and_is_skipped_when_rerun(proto, tmp_path):
    out = str(tmp_path / "c")
    r = run_one("medium", "D1U0P1", 1, proto, out)
    d = run_dir(out, "medium", "D1U0P1", 1)
    assert r["status"] == "done" and sorted(os.listdir(d)) == ["done.json", "eval.csv", "meta.json", "model.pt",
                                                               "training.csv"]
    assert not os.path.exists(d + ".tmp")
    tr = list(csv.DictReader(open(os.path.join(d, "training.csv"))))
    assert list(tr[0].keys()) == TRAIN_COLS and len(tr) == 4
    assert tr[0]["config"] == "D1U0P1" and tr[0]["noise"] == "medium" and tr[0]["env_seed"] == "10000"
    ev = list(csv.DictReader(open(os.path.join(d, "eval.csv"))))
    assert list(ev[0].keys()) == EVAL_COLS and len(ev) == 3
    assert [int(e["eval_seed"]) for e in ev] == [200000, 200001, 200002]     # mêmes graines pour tous
    assert ev[0]["use_double"] == "True" and ev[0]["use_dueling"] == "False" and ev[0]["use_per"] == "True"
    meta = json.load(open(os.path.join(d, "meta.json")))
    assert meta["dqn"]["use_double"] is True and meta["dqn"]["use_per"] is True
    assert meta["protocol_hash"] == protocol_hash(proto)
    assert is_done(out, "medium", "D1U0P1", 1) and not is_done(out, "medium", "D1U0P1", 2)
    mtime = os.path.getmtime(os.path.join(d, "done.json"))
    assert run_one("medium", "D1U0P1", 1, proto, out)["status"] == "skipped"     # reprise : rien n'est refait
    assert os.path.getmtime(os.path.join(d, "done.json")) == mtime


def test_incomplete_tmp_folder_from_a_crash_is_cleaned_and_rerun(proto, tmp_path):
    out = str(tmp_path / "c")
    tmp = run_dir(out, "low", "D0U0P0", 0) + ".tmp"
    os.makedirs(tmp)
    open(os.path.join(tmp, "training.csv"), "w").write("garbage")
    assert not is_done(out, "low", "D0U0P0", 0)
    assert run_one("low", "D0U0P0", 0, proto, out)["status"] == "done"
    assert is_done(out, "low", "D0U0P0", 0) and not os.path.exists(tmp)


def test_resuming_with_another_protocol_is_refused(proto, tmp_path):
    out = str(tmp_path / "c")
    run_one("low", "D0U0P0", 0, proto, out)
    p2 = copy.deepcopy(proto)
    p2["dqn"]["lr"] = 0.001
    with pytest.raises(RuntimeError):
        run_one("low", "D0U0P0", 0, p2, out)


def test_same_run_twice_gives_identical_results(proto, tmp_path):
    a, b = str(tmp_path / "a"), str(tmp_path / "b")
    run_one("high", "D1U1P1", 2, proto, a)
    run_one("high", "D1U1P1", 2, proto, b)
    for name in ("training.csv", "eval.csv"):
        assert open(os.path.join(run_dir(a, "high", "D1U1P1", 2), name)).read() == \
               open(os.path.join(run_dir(b, "high", "D1U1P1", 2), name)).read()


def test_collect_merges_only_finished_runs_and_baselines(proto, tmp_path):
    out = str(tmp_path / "c")
    run_one("low", "D0U0P0", 0, proto, out)
    run_one("low", "D1U1P1", 1, proto, out)
    os.makedirs(os.path.join(out, "low", "D0U1P0", "seed_0.tmp"))               # run interrompu : ignoré
    os.makedirs(os.path.join(out, "baselines"))
    with open(os.path.join(out, "baselines", "eval.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=EVAL_COLS)
        w.writeheader()
        w.writerow({"kind": "baseline", "config": "random", "noise": "low", "seed": 0, "eval_seed": 200000,
                    "return": -400.0})
    info = collect(out, str(tmp_path / "t.csv"), str(tmp_path / "e.csv"))
    assert info == {"runs": 2, "training_rows": 8, "eval_rows": 3 + 3 + 1}
    kinds = [r["kind"] for r in csv.DictReader(open(tmp_path / "e.csv"))]
    assert kinds.count("agent") == 6 and kinds.count("baseline") == 1
