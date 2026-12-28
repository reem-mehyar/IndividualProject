"""Shared `botsim.model.Simulation.step` already decides whether an
attended, out-of-confidence follow is removed (independently with probability
q). This subclass changes only how selected follows are replaced.

Edge convention: follower -> followed. Each human keeps the same number of
followees; replacement is a mixture of weighted directed two-hop discovery
and uniform global discovery. Local discovery falls back to global if empty.

Follow-back (optional, ``follow_back > 0``)
-------------------------------------------
When human u newly follows a human w, w follows u back with probability
``follow_back``. To keep w's out-degree fixed, the follow-back OVERWRITES one
of w's existing *one-way human* follows (a followee z that does not follow w
back). Mutual ties and bot follows are never displaced, so follow-back does
not destroy reciprocity elsewhere and does not erode bot exposure. If w has
no such follow, the follow-back is skipped. With ``follow_back = 0`` the
follow-back stage is disabled. With local_probability=0, the replacement
algorithm retains its previous batched random draws.

Optional ``follow_back_gate``: w only follows back if |x_u - x_w| <= eps_w
(opinion-compatible). This lowers the effective follow-back rate, so
``follow_back`` must be raised to compensate.
"""

from __future__ import annotations
import numpy as np
from botsim.model import Simulation


class AdaptiveSimulation(Simulation):
    """Every account unfollowed by a human during a timestep is
    excluded from all of that human's replacement draws for that timestep.
    """

    def __init__(self, *args, follow_back: float = 0.0,
                 follow_back_gate: bool = False,
                 local_probability: float = 0.0, **kwargs):
        super().__init__(*args, **kwargs)
        if not 0.0 <= float(follow_back) <= 1.0:
            raise ValueError("follow_back must be in [0, 1]")
        if not 0.0 <= float(local_probability) <= 1.0:
            raise ValueError("local_probability must be in [0, 1]")
        self.local_probability = float(local_probability)
        self.n_local_replacements = 0
        self.n_global_replacements = 0  # includes local fallbacks
        self.n_local_fallbacks = 0
        self.follow_back = float(follow_back)
        self.follow_back_gate = bool(follow_back_gate)
        self.n_follow_back_total = 0
        self.last_follow_backs = 0
        self._rng_fb = None
        if self.follow_back > 0:
            # Separate stream so replacement draws are unchanged by follow-back.
            try:
                self._rng_fb = self.rng_replacement.spawn(1)[0]
            except AttributeError:  # numpy < 1.25
                self._rng_fb = np.random.default_rng(
                    int(self.rng_replacement.integers(2**63)))

    def _rewire(self, followers: np.ndarray, slots: np.ndarray, old: np.ndarray, ) -> int:
        """Replace selected follows without self-follows, duplicates or re-follows.
        ``followers``, ``slots`` and ``old`` come from the inherited ``step``.
        Returns the number of new follows pointing to bots."""
        pool_size = ( self.n_nodes if self.replacement_candidates == "all_nodes" else self.n_humans )
        new_bot_follows = 0
        new_human_follows = []          # (follower u, followed w) pairs this step
        just_unfollowed = {}            # human -> accounts it dropped this step

        # All local candidates are computed from the same post-removal graph.
        # The inherited step() has not actually removed the selected edges yet.
        frozen = None
        if self.local_probability > 0:
            frozen = self.followees.copy()
            frozen[followers, slots] = -1

        for human in np.unique(followers):
            mask = followers == human
            human_slots = slots[mask]
            unfollowed = old[mask]
            just_unfollowed[int(human)] = set(unfollowed.tolist())
            row = self.followees[int(human)]

            allowed = np.ones(pool_size, dtype=bool)
            allowed[int(human)] = False
            existing = row[row >= 0]
            allowed[existing[existing < pool_size]] = False
            banned = unfollowed[(unfollowed >= 0) & (unfollowed < pool_size)]
            allowed[banned] = False

            candidates = np.flatnonzero(allowed)
            if len(candidates) < len(human_slots):
                raise RuntimeError( f"Human {human} needs {len(human_slots)} replacement follows, " f"but only {len(candidates)} eligible accounts remain" )

            if frozen is None:
                # Preserve the original uniform-only baseline and RNG draws.
                replacements = self.rng_replacement.choice(
                    candidates, size=len(human_slots), replace=False
                )
                self.n_global_replacements += len(replacements)
            else:
                # Count directed paths human -> intermediary -> candidate.
                intermediaries = frozen[int(human)]
                intermediaries = intermediaries[intermediaries >= 0]
                two_hop = frozen[intermediaries].ravel()
                two_hop = two_hop[(two_hop >= 0) & (two_hop < pool_size)]
                weights = np.bincount(two_hop, minlength=pool_size)
                weights[~allowed] = 0

                replacements = np.empty(len(human_slots), dtype=np.int64)
                for k in range(len(human_slots)):
                    use_local = self.rng_replacement.random() < self.local_probability
                    if use_local and weights.sum() > 0:
                        candidate = self.rng_replacement.choice(
                            pool_size, p=weights / weights.sum()
                        )
                        self.n_local_replacements += 1
                    else:
                        candidate = self.rng_replacement.choice(np.flatnonzero(allowed))
                        self.n_global_replacements += 1
                        if use_local:
                            self.n_local_fallbacks += 1

                    replacements[k] = candidate
                    # A replacement cannot be selected again in this timestep.
                    allowed[candidate] = False
                    weights[candidate] = 0
            row[human_slots] = replacements
            new_bot_follows += int(np.count_nonzero(replacements >= self.n_humans))
            if self._rng_fb is not None:
                for w in replacements[replacements < self.n_humans]:
                    new_human_follows.append((int(human), int(w)))

        self.last_follow_backs = 0
        if self._rng_fb is not None and new_human_follows:
            self.last_follow_backs = self._follow_back(new_human_follows, just_unfollowed)
            self.n_follow_back_total += self.last_follow_backs
        return new_bot_follows

    def _follow_back(self, new_follows: list[tuple[int, int]], just_unfollowed: dict) -> int:
        """Second pass: each newly followed human may follow its follower back."""
        rng, nh = self._rng_fb, self.n_humans
        protected = {}                       # w -> accounts w just followed (not overwritable)
        for u, w in new_follows:
            protected.setdefault(u, set()).add(w)
        made = 0
        for k in rng.permutation(len(new_follows)):
            u, w = new_follows[int(k)]
            if rng.random() >= self.follow_back:
                continue
            row_w = self.followees[w]
            if (row_w == u).any():           # w already follows u
                continue
            if u in just_unfollowed.get(w, ()):   # w dropped u this very step
                continue
            if self.follow_back_gate and abs(float(self.x[u]) - float(self.x[w])) > self.eps[w]:
                continue
            keep = protected.get(w, ())
            options = []
            for j, z in enumerate(row_w):
                if z < 0 or z >= nh or int(z) in keep:
                    continue                 # padding, bot follow, or follow made this step
                if (self.followees[int(z)] == w).any():
                    continue                 # mutual tie: never displace
                options.append(j)
            if not options:
                continue
            row_w[options[int(rng.integers(len(options)))]] = u
            protected.setdefault(w, set()).add(u)
            made += 1
        return made