"""The conditional (Karp-Luby) estimator of the coverage credit, against inclusion-exclusion."""

import numpy as np
import pytest
import torch

from mwrl import (
    GroupedRLConfig,
    Runner,
    StepResult,
    conditional_l2o_advantages,
    coverage_l2o_advantages,
    mwrl_group_advantages,
)
from mwrl.credit import _mc_shared_l2o, as_rows, nu_upset_geometric


def proposals(rng, n, k, smallest, largest):
    """K witnesses that share many variables: the second holds the first, the third repeats it, some fail."""
    shared = rng.choice(n, smallest, replace=False)
    masks = []
    for _ in range(k):
        kept = shared[rng.random(smallest) < 0.9]
        added = rng.choice(n, rng.integers(1, largest - smallest), replace=False)
        masks.append(sum(1 << c for c in {*kept.tolist(), *added.tolist()}))
    masks[1], masks[2] = masks[0] | 1 << int(rng.integers(n)), masks[0]
    return masks, [True, *(rng.random(k - 1) < 0.8).tolist()]


def coverage(sets, p):
    """The probability that a random set contains one of ``sets``, summed over all subsets of the variables."""
    every = (np.arange(2 ** len(p))[:, None] >> np.arange(len(p))) & 1
    return np.prod(np.where(every, p, 1 - p), 1)[(every @ sets.T == sets.sum(1)).any(1)].sum()


def by_hand(sets, succ, p):
    """The credit of each witness, minus the mean credit of the others in the group without it."""
    def credit(i, group):
        return coverage(sets[group], p) - coverage(sets[[g for g in group if g != i]], p) if i in group else 0.0

    k, group = len(sets), np.flatnonzero(succ).tolist()
    without = [[g for g in group if g != i] for i in range(k)]
    return [credit(i, group) - sum(credit(j, without[i]) for j in range(k) if j != i) / (k - 1) for i in range(k)]


@pytest.mark.parametrize("how, close", [({}, 1e-9), ({"exact": 0, "samples": 100_000}, 0.01)])
def test_small_witnesses(how, close):
    rng = np.random.default_rng(0)
    for _ in range(6):
        masks, succ = proposals(rng, 10, 8, 3, 7)
        sets, p = as_rows([*masks, 1 << 9])[:-1].astype(int), rng.uniform(0.4, 0.95, 10)  # one probability per variable
        got = conditional_l2o_advantages(sets, np.array(succ), np.log(p), rng, **how)
        unit = max(np.prod(p[row == 1]) for row, s in zip(sets, succ, strict=True) if s)
        assert np.allclose(got, np.array(by_hand(sets, succ, p)) / unit, rtol=0, atol=close)


def test_large_witnesses():
    rng, p = np.random.default_rng(1), 0.7
    masks, succ = proposals(rng, 160, 6, 60, 90)
    assert not any(_mc_shared_l2o(masks, succ, p, 20_000, rng))  # no random set contains a witness
    sets = as_rows(masks)
    got = conditional_l2o_advantages(sets, np.array(succ), np.full(160, np.log(p)), rng, exact=0, samples=20_000)
    want = np.array(coverage_l2o_advantages(masks, succ, nu_upset=nu_upset_geometric(p)))  # inclusion-exclusion
    assert np.allclose(got, want / p ** sets[succ].sum(1).min(), rtol=0, atol=0.02)


def test_a_group_with_one_success_or_none():
    rng = np.random.default_rng(2)
    log_p = np.full(3, np.log(0.5))
    sets = as_rows([0b011, 0b110, 0b111])
    assert conditional_l2o_advantages(sets, np.zeros(3, dtype=bool), log_p, rng).tolist() == [0, 0, 0]
    assert conditional_l2o_advantages(sets, np.array([True, False, False]), log_p, rng).tolist() == [1, -0.5, -0.5]


@pytest.mark.parametrize("scope", ["group", "update"])
def test_the_advantage_of_a_group(scope):
    masks, succ = proposals(np.random.default_rng(3), 14, 8, 3, 7)
    a, b = (
        mwrl_group_advantages(
            terminal_masks=masks, canon_masks=masks, successes=succ, rewards=[float(s) for s in succ],
            config=GroupedRLConfig(
                witness_nu="geometric", witness_nu_p=0.7, witness_mc_estimator=estimator,
                witness_normalize=scope == "group", witness_normalization_scope=scope,
            ),
            device=torch.device("cpu"),
        )
        for estimator in ("shared", "conditional")
    )
    assert torch.allclose(a, b, atol=1e-4 * float(a.abs().max()))
    with pytest.raises(ValueError, match="needs witness_nu"):
        GroupedRLConfig(witness_mc_estimator="conditional")


class Pick:
    """Pick variables one at a time, then stop: the set succeeds when it holds one of the planted witnesses."""

    num_obs, num_actions, contexts = 8, 9, [(0b00000011, 0b00001100, 0b11000001)]

    def seen(self):
        bits = np.array([(self.chosen >> i) & 1 for i in range(8)])
        return np.float32(bits), np.append(bits == 0, True)

    def reset(self, planted):
        self.planted, self.chosen = planted, 0
        return self.seen()

    def step(self, action):
        self.chosen |= 1 << action if action < 8 else 0
        done = action == 8 or self.chosen == 255
        success = done and any(w & self.chosen == w for w in self.planted)
        obs, mask = self.seen()
        return StepResult(obs, mask, float(success), done, witness=self.chosen if done else 0, success=success)


def test_the_runner_finds_the_planted_witnesses():
    config = GroupedRLConfig(
        updates=80, task_batch_size=2, group_size=24, learning_rate=1e-2, witness_nu="geometric", witness_nu_p=0.7,
        witness_mc_samples=500, witness_mc_estimator="conditional",
    )
    runs = []
    for _ in range(2):
        runner = Runner(Pick(), config, seed=0)
        runner.train()
        runs.append([r.witness for r in runner._rollout_group(Pick.contexts[0], 200) if r.success])
    assert set(Pick.contexts[0]) <= set(runs[0])
    assert runs[0] == runs[1]  # the seed decides the random sets too
