"""Tests du réglage (étude 2, phase A) : grille, découpage en 3 notebooks, séparation des graines."""
import json

from cyberdef.dqn import DQNConfig
from cyberdef.tuning import (GRID, TUNING_NOISES, TUNING_SEEDS, VALIDATION_SEED_BASE, make_tuning_cfg, shard, tuning_jobs)

PROTO = json.load(open("configs/protocol.json", encoding="utf-8"))


def test_grid_has_untouched_reference_and_valid_keys():
    assert GRID["ref"] == {}
    fields = set(DQNConfig.__dataclass_fields__)
    for name, ov in GRID.items():
        assert set(ov) <= fields, name


def test_tuning_cfg_applies_overrides_and_keeps_base_dqn():
    for name, ov in GRID.items():
        cfg = make_tuning_cfg(PROTO, name)
        assert not (cfg.use_double or cfg.use_dueling or cfg.use_per)       # réglage sur le DQN de base
        for k, v in ov.items():
            assert getattr(cfg, k) == v
    ref = make_tuning_cfg(PROTO, "ref")
    assert ref.lr == PROTO["dqn"]["lr"] and ref.gamma == PROTO["dqn"]["gamma"]


def test_jobs_count_and_shards_partition_them():
    jobs = tuning_jobs()
    assert len(jobs) == len(GRID) * len(TUNING_NOISES) * len(TUNING_SEEDS) == 72
    parts = [shard(jobs, k, 3) for k in range(3)]
    assert sorted(j for p in parts for j in p) == sorted(jobs)
    assert not (set(parts[0]) & set(parts[1])) and not (set(parts[1]) & set(parts[2]))
    assert all(len(p) == 24 for p in parts)


def test_tuning_seeds_never_overlap_study1_or_its_evaluation():
    assert not set(TUNING_SEEDS) & set(range(8))                       # graines d'entraînement distinctes
    assert VALIDATION_SEED_BASE != PROTO["evaluation"]["eval_seed_base"]
    assert VALIDATION_SEED_BASE + 100 <= min(TUNING_SEEDS) * PROTO["env_seed_stride"]
