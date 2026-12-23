"""Shared `botsim.model.Simulation.step` already decides whether an
attended, out-of-confidence follow is removed (independently with probability
q). This subclass changes only how selected follows are replaced.

Edge convention: follower -> followed. Each human keeps the same number of
followees; new follows are sampled uniformly from allowed accounts.
"""

from __future__ import annotations
import numpy as np
from botsim.model import Simulation

class AdaptiveSimulation(Simulation):
    """Every account unfollowed by a human during a timestep is
    excluded from all of that human's replacement draws for that timestep.
    """

    def _rewire( self, followers: np.ndarray, slots: np.ndarray, old: np.ndarray, ) -> int:
        """Replace selected follows without self-follows, duplicates or re-follows.
        ``followers``, ``slots`` and ``old`` come from the inherited ``step``.
        Returns the number of new follows pointing to bots."""
        pool_size = ( self.n_nodes if self.replacement_candidates == "all_nodes" else self.n_humans )
        new_bot_follows = 0

        # step() supplies rows grouped by follower; np.unique keeps the groups
        # deterministic regardless of their order.
        for human in np.unique(followers):
            mask = followers == human
            human_slots = slots[mask]
            unfollowed = old[mask]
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

            replacements = self.rng_replacement.choice( candidates, size=len(human_slots), replace=False )
            row[human_slots] = replacements
            new_bot_follows += int(np.count_nonzero(replacements >= self.n_humans))

        return new_bot_follows
