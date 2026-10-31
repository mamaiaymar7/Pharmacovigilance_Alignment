"""M5 - genetic algorithm tuning (w1..w4, tau, k) exactly as in Section 3.8 of the article.

Population 40, <= 60 generations, early stop after 10 generations without improvement, tournament size 3,
uniform crossover p=0.5, Gaussian mutation sigma=0.1 / rate 0.2 per gene, elitism 2.
Fitness = mean F1 over 5 folds of the validation PTs. Everything is precomputed, so an evaluation is a
weighted sum + threshold.
"""
from __future__ import annotations
from dataclasses import dataclass, field

import numpy as np

from .features import FeatureTable
from .scoring import REL_THRESHOLD, _group_max, normalize_weights, score

TAU_RANGE = (0.3, 0.95)
HOPS = (1, 2, 3)


@dataclass
class Individual:
    w: np.ndarray          # 4 weights on the simplex
    tau: float
    k: int


@dataclass
class GAResult:
    best: Individual
    fitness: float
    history: list[float] = field(default_factory=list)
    n_evals: int = 0


class FitnessEvaluator:
    """Mean F1 over n_folds folds of the (validation) PTs; recall counts gold pairs missed by blocking."""

    def __init__(self, ft: FeatureTable, gold: dict[str, set[str]], n_folds: int = 5, seed: int = 0):
        self.ft = ft
        srcs = sorted(gold)
        rng = np.random.default_rng(seed)
        perm = rng.permutation(len(srcs))
        self.fold_of = {srcs[i]: j % n_folds for j, i in enumerate(perm)}
        self.n_folds = n_folds
        self.is_gold = np.array([t in gold.get(s, ()) for s, t in zip(ft.src, ft.tgt)])
        self.pair_fold = np.array([self.fold_of.get(s, -1) for s in ft.src])
        self.gold_per_fold = np.zeros(n_folds)
        for s, g in gold.items():
            self.gold_per_fold[self.fold_of[s]] += len(g)
        self.n_evals = 0

    def __call__(self, ind: Individual) -> float:
        self.n_evals += 1
        sc = score(self.ft, ind.w, ind.k)
        keep = (sc >= ind.tau) & (sc >= REL_THRESHOLD * _group_max(self.ft.src, sc))
        f1s = []
        for f in range(self.n_folds):
            m = self.pair_fold == f
            tp = np.sum(keep & self.is_gold & m)
            npred = np.sum(keep & m)
            denom = npred + self.gold_per_fold[f]
            f1s.append(2 * tp / denom if denom else 0.0)
        return float(np.mean(f1s))


def _random_individual(rng) -> Individual:
    return Individual(rng.dirichlet(np.ones(4)), float(rng.uniform(*TAU_RANGE)), int(rng.choice(HOPS)))


def _tournament(pop, fit, rng, size=3):
    idx = rng.choice(len(pop), size=size, replace=False)
    return pop[idx[np.argmax([fit[i] for i in idx])]]


def _crossover(a: Individual, b: Individual, rng, p=0.5) -> Individual:
    pick = rng.random(6) < p
    w = np.where(pick[:4], a.w, b.w)
    return Individual(normalize_weights(w), a.tau if pick[4] else b.tau, a.k if pick[5] else b.k)


def _mutate(x: Individual, rng, sigma=0.1, rate=0.2) -> Individual:
    w, tau, k = x.w.copy(), x.tau, x.k
    for i in range(4):
        if rng.random() < rate:
            w[i] += rng.normal(0, sigma)
    if rng.random() < rate:
        tau = float(np.clip(tau + rng.normal(0, sigma), *TAU_RANGE))
    if rng.random() < rate:
        k = int(np.clip(k + rng.choice([-1, 1]), 1, 3))
    return Individual(normalize_weights(w), tau, k)


def run_ga(evaluator: FitnessEvaluator, seed: int = 0, pop_size: int = 40, max_gen: int = 60,
           patience: int = 10, elitism: int = 2, seed_equal_weights: bool = True) -> GAResult:
    rng = np.random.default_rng(seed)
    pop = [_random_individual(rng) for _ in range(pop_size)]
    if seed_equal_weights:  # guarantees GA >= equal-weights baseline at tau=0.6, k=2
        pop[0] = Individual(np.full(4, 0.25), 0.6, 2)
    fit = [evaluator(i) for i in pop]
    best_i = int(np.argmax(fit))
    best, best_f = pop[best_i], fit[best_i]
    history, stale = [best_f], 0
    for _ in range(max_gen):
        order = np.argsort(fit)[::-1]
        nxt = [pop[i] for i in order[:elitism]]
        while len(nxt) < pop_size:
            child = _mutate(_crossover(_tournament(pop, fit, rng), _tournament(pop, fit, rng), rng), rng)
            nxt.append(child)
        pop, fit = nxt, [evaluator(i) for i in nxt]
        gi = int(np.argmax(fit))
        if fit[gi] > best_f + 1e-12:
            best, best_f, stale = pop[gi], fit[gi], 0
        else:
            stale += 1
        history.append(best_f)
        if stale >= patience:
            break
    return GAResult(best, best_f, history, evaluator.n_evals)


def run_random_search(evaluator: FitnessEvaluator, budget: int, seed: int = 0) -> GAResult:
    """Baseline for the 'is an evolutionary search justified?' comparison (Section 4.4)."""
    rng = np.random.default_rng(seed)
    best, best_f, hist = None, -1.0, []
    for _ in range(budget):
        ind = _random_individual(rng)
        f = evaluator(ind)
        if f > best_f:
            best, best_f = ind, f
        hist.append(best_f)
    return GAResult(best, best_f, hist, budget)
