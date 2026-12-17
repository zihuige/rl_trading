"""Do two networks behave the same? Compared by outcome (reward and next situation), not only by the choice label,
since different choices (an order that never fills, say) can lead to the same thing."""
import numpy as np


def same_situation(choices, R, N, pairs, seed=0):
    """Over the network pairs: percent of situations with the same choice, with the same outcome, and the same-outcome
    percent expected by chance. Chance: one network's choices are shuffled across situations, so the pair agrees only as
    often as their overall habits make likely. Choices are arrays of action numbers, one per network."""
    rng = np.random.default_rng(seed)
    row = np.arange(len(R))

    def outcome(a, b):
        return np.mean((np.abs(R[row, a] - R[row, b]) < 1e-12) & (np.abs(N[row, a] - N[row, b]).max(1) < 1e-12))
    return [100 * np.mean(v) for v in (
        [np.mean(choices[a] == choices[b]) for a, b in pairs],
        [outcome(choices[a], choices[b]) for a, b in pairs],
        [outcome(choices[a], rng.permutation(choices[b])) for a, b in pairs])]
