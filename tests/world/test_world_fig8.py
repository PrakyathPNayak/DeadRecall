"""The fig8 world: path, appearance, aliasing, novelty, pairing, events and leaks."""

from dataclasses import fields
from pathlib import Path

import numpy as np
import pytest
import yaml

from deadrecall.contracts import SensorLog
from deadrecall.registry import build
from deadrecall.world.fig8 import _deal_looks

PILOT_A = yaml.safe_load((Path(__file__).parents[2] / "configs/data/pilot_a.yaml").read_text())


def make(seed=0, **params):
    return build("world", {"name": "fig8", **params}).generate(seed)


def same(a, b):
    for f in fields(a):
        x, y = getattr(a, f.name), getattr(b, f.name)
        if isinstance(x, np.ndarray):
            np.testing.assert_array_equal(x, y, err_msg=f.name)
        else:
            assert x == y, f.name


@pytest.fixture(scope="module")
def aliased():
    return make(alias=10, novel=0.1)


def test_one_seed_gives_one_world_and_another_seed_another(aliased):
    log, truth = make(alias=10, novel=0.1)
    same(log, aliased[0])
    same(truth, aliased[1])
    other = make(seed=1, alias=10, novel=0.1)[0]
    assert not np.array_equal(other.v, log.v)
    assert not np.array_equal(other.appearance, log.appearance)


@pytest.mark.parametrize("spec", PILOT_A["worlds"], ids=lambda s: f"x{s['alias']}")
def test_pilot_conditions_share_odometry_and_are_well_formed(spec):
    log, truth = build("world", spec).generate(3)
    base, base_truth = make(seed=3)
    np.testing.assert_array_equal(log.v, base.v)
    np.testing.assert_array_equal(log.omega, base.omega)
    np.testing.assert_array_equal(truth.poses, base_truth.poses)
    assert log.appearance.dtype == np.float32
    np.testing.assert_allclose(np.linalg.norm(log.appearance, axis=1), 1, atol=1e-6)


def test_path_is_a_closed_figure_eight_from_the_origin():
    log, truth = make()
    n_lap = len(log.t) / 3
    assert np.linalg.norm(truth.poses[0, :2]) <= 0.1 + 1e-9 and abs(truth.poses[0, 2]) < 1e-3
    assert np.linalg.norm(truth.poses[-1, :2]) < 0.1  # laps close, up to a rounded sample count
    steps = np.linalg.norm(np.diff(truth.poses[:, :2], axis=0), axis=1)
    np.testing.assert_allclose(steps, 0.1, rtol=1e-3)
    half_way = truth.poses[round(n_lap / 2) - 1]
    assert np.linalg.norm(half_way[:2]) < 0.2  # the crossing
    assert abs(abs(half_way[2]) - np.pi / 2) < 0.02  # crossed at a right angle


def test_truth_lines_up_with_the_log(aliased):
    log, truth = aliased
    np.testing.assert_array_equal(truth.t, log.t)
    assert truth.poses.shape == (len(log.t), 3)
    np.testing.assert_allclose(log.t, np.arange(1, len(log.t) + 1) * log.dt)
    np.testing.assert_array_equal(log.obs_index, np.arange(4, len(log.t), 5))
    for a in (truth.obs_place, truth.obs_look, truth.obs_novel, log.appearance):
        assert len(a) == len(log.obs_index)
    # Each place is one short stretch of road, seen at the pose that obs_index points to.
    at = truth.poses[log.obs_index, :2]
    for place in np.unique(truth.obs_place):
        seen = at[truth.obs_place == place]
        assert np.linalg.norm(seen - seen.mean(axis=0), axis=1).max() < 2.0
    assert len(np.unique(truth.obs_place)) == 320


def test_extra_laps_repeat_route_places_and_looks_with_fresh_noise():
    short, short_truth = make(alias=4, novel=0.1, laps=3)
    long, truth = make(alias=4, novel=0.1, laps=6)
    n, m = len(short.t), len(short.obs_index)
    # The first half is the shorter run, bit for bit.
    for name in ("t", "v", "omega"):
        np.testing.assert_array_equal(getattr(long, name)[:n], getattr(short, name))
    np.testing.assert_array_equal(long.obs_index[:m], short.obs_index)
    np.testing.assert_array_equal(long.appearance[:m], short.appearance)
    np.testing.assert_array_equal(truth.poses[:n], short_truth.poses)
    for name in ("obs_place", "obs_look", "obs_novel"):
        np.testing.assert_array_equal(getattr(truth, name)[:m], getattr(short_truth, name))
    # Later laps drive the same route past the same places, whose looks have not changed.
    first_lap = truth.poses[: n // 3 + 1, :2]
    for p in truth.poses[n::997, :2]:
        assert np.linalg.norm(first_lap - p, axis=1).min() < 0.06
    genuine = ~truth.obs_novel
    for place in range(320):
        assert len(np.unique(truth.obs_look[genuine & (truth.obs_place == place)])) == 1
    # Revisits look alike, but never identical.
    a, b = long.appearance[:m], long.appearance[m:2 * m]
    pair = (truth.obs_look[:m] == truth.obs_look[m:2 * m]) & genuine[:m] & genuine[m:2 * m]
    cosine = (a * b).sum(axis=1)[pair]
    assert 0.75 < cosine.mean() < 0.85 and cosine.max() < 0.95


@pytest.mark.parametrize("alias", [1, 4, 10, 40])
@pytest.mark.parametrize("seed", range(5))
def test_alias_groups_have_the_right_size_and_are_far_apart(alias, seed):
    log, truth = make(seed=seed, alias=alias, dim=8)
    at = truth.poses[log.obs_index, :2]
    places = np.arange(320)
    centre = np.stack([at[truth.obs_place == p].mean(axis=0) for p in places])
    look = np.array([truth.obs_look[truth.obs_place == p][0] for p in places])
    assert (np.bincount(look) == alias).all()
    if alias == 1:
        return
    gaps = [
        np.linalg.norm(centre[a] - centre[b])
        for g in range(look.max() + 1)
        for a in places[look == g]
        for b in places[look == g]
        if a < b
    ]
    # Centres are estimated from the observations, hence the 1 m allowance.
    assert min(gaps) > min(20.0, 0.2 * 629 / alias) - 1.0
    assert np.median(gaps) > 60.0  # spread over the map


@pytest.mark.parametrize("alias", [2, 3, 4, 10, 40])
def test_dealing_looks_succeeds_on_every_seed(alias):
    """A failure here would first show up as a crash on some later seed."""
    log, truth = make(dim=2)
    at = truth.poses[log.obs_index, :2]
    centres = np.stack([at[truth.obs_place == p].mean(axis=0) for p in range(320)])
    for seed in range(200):
        _deal_looks(centres, alias, min(20.0, 0.2 * 629.3 / alias), np.random.default_rng(seed))


def test_aliased_places_cannot_be_told_apart_but_other_places_can(aliased):
    log, truth = aliased
    ok = ~truth.obs_novel
    a, place, look = log.appearance[ok], truth.obs_place[ok], truth.obs_look[ok]
    cosine = a @ a.T
    upper = np.triu(np.ones_like(cosine, bool), 1)
    same_look = look[:, None] == look[None]
    same_place = place[:, None] == place[None]
    true = cosine[same_place & upper]
    alias = cosine[same_look & ~same_place & upper]
    other = cosine[~same_look & upper]
    assert abs(true.mean() - alias.mean()) < 0.005 and abs(true.std() - alias.std()) < 0.005
    assert abs(other.mean()) < 0.02 and other.max() < true.mean()


def test_novel_share_is_right_and_novel_descriptors_match_nothing():
    log, truth = make(alias=40, novel=0.3)
    m = len(truth.obs_novel)
    assert abs(truth.obs_novel.mean() - 0.3) < 4 * np.sqrt(0.3 * 0.7 / m)
    np.testing.assert_array_equal(truth.obs_look == -1, truth.obs_novel)
    cosine = log.appearance[truth.obs_novel] @ log.appearance.T
    np.put_along_axis(cosine, np.flatnonzero(truth.obs_novel)[:, None], 0, axis=1)
    assert np.abs(cosine).max() < 0.7
    assert make()[1].obs_novel.sum() == 0


def test_blend_makes_the_descriptor_a_smooth_function_of_position():
    def worst_step(blend):
        """Lowest cosine between observations 0.1 m apart."""
        log = make(laps=1, look_noise=0.0, blend=blend, obs_every=1)[0]
        return (log.appearance[1:] * log.appearance[:-1]).sum(axis=1).min()

    assert worst_step(0.7) > 0.9
    assert worst_step(0.0) < 0.3  # discrete places: unrelated across a boundary


def test_kidnap_moves_the_robot_but_not_the_odometry():
    log, truth = make(kidnap_at=(0.4,), kidnap_dist=100.0, drift=0.0)
    plain, _ = make(drift=0.0)
    jump = np.linalg.norm(np.diff(truth.poses[:, :2], axis=0), axis=1)
    k = int(np.argmax(jump)) + 1
    assert jump.max() > 20 and (np.delete(jump, k - 1) < 0.11).all()
    (event,) = truth.events["kidnaps"]
    assert log.t[k - 1] <= event["t"] + 1e-9 < log.t[k]
    np.testing.assert_allclose(log.v, plain.v)
    assert np.abs(log.omega).max() < 1.05 * np.abs(plain.omega).max()  # no spike at the jump
    assert not make()[1].events


def test_scene_change_gives_some_places_a_new_look():
    log, truth = make(alias=4, scene_change=0.25)
    (event,) = truth.events["scene_changes"]
    assert 0.15 < len(event["places"]) / 320 < 0.35
    late = log.t[log.obs_index] > event["t"]
    for place in range(320):
        here = truth.obs_place == place
        before, after = set(truth.obs_look[here & ~late]), set(truth.obs_look[here & late])
        assert len(before) == len(after) == 1
        assert (before != after) == (place in event["places"])


def test_log_carries_no_truth():
    """Same metadata for every seed and condition, and only the fields of the contract."""
    plain, hard = make(seed=0)[0], make(
        seed=7, alias=40, novel=0.3, kidnap_at=(0.5,), scene_change=0.5
    )[0]
    assert {f.name for f in fields(SensorLog)} == set(vars(hard))
    for name in ("name", "dt", "nominal", "extra"):
        assert getattr(plain, name) == getattr(hard, name)
    assert hard.extra == {}
    assert set(hard.nominal) == {"sigma_v", "sigma_omega", "sigma_bias", "sigma_scale"}
    np.testing.assert_array_equal(plain.t, hard.t)
    np.testing.assert_array_equal(plain.obs_index, hard.obs_index)
    # Novel descriptors have no telltale norm.
    log, truth = make(novel=0.5)
    norm = np.linalg.norm(log.appearance.astype(float), axis=1)
    assert abs(norm[truth.obs_novel].mean() - norm[~truth.obs_novel].mean()) < 1e-7


def test_bad_parameters_are_rejected():
    for bad in ({"alias": 0}, {"novel": 1.5}, {"kidnap_at": (2.0,)}, {"scene_change": -1}):
        with pytest.raises(ValueError):
            make(**bad)
