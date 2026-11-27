"""Bounded reset-only RSI bank. Admission certificates are supplied by the env."""
from __future__ import annotations
import copy
import torch


class RecoveryBank:
    def __init__(self, canonical, capacity=256, seed=191, max_distance=.25):
        if capacity < 1 or max_distance <= 0:
            raise ValueError('Invalid bank bounds')
        self.canonical = self._copy(canonical)
        self.capacity, self.max_distance = int(capacity), float(max_distance)
        self.generator = torch.Generator(device='cpu').manual_seed(seed)
        self.entries, self.seen_ids = [], set()

    @staticmethod
    def _copy(state):
        if not isinstance(state, dict) or not state:
            raise ValueError('Complete state must be a nonempty dict')
        def clone(value):
            if isinstance(value, torch.Tensor):
                if not torch.isfinite(value).all():
                    raise ValueError('Nonfinite state')
                return value.detach().cpu().clone()
            if isinstance(value, dict):
                return {k: clone(v) for k, v in value.items()}
            if isinstance(value, (tuple, list)):
                return type(value)(clone(v) for v in value)
            return copy.deepcopy(value)
        return clone(state)

    def admit(self, unique_id, state, *, complete, valid, safe_success,
              real_trajectory, near_canonical_distance, heldout=False):
        # No automatic success relaxation or synthesis of successful trajectories.
        if (heldout or not all((complete, valid, safe_success, real_trajectory))
                or not 0 <= near_canonical_distance <= self.max_distance):
            return False
        unique_id = str(unique_id)
        if not unique_id or unique_id in self.seen_ids:
            return False
        candidate = self._copy(state)
        if set(candidate) != set(self.canonical):
            raise ValueError('Complete state schema mismatch')
        self.seen_ids.add(unique_id)
        self.entries.append((unique_id, candidate))
        self.entries = self.entries[-self.capacity:]
        return True

    def sample(self, count):
        if count < 0:
            raise ValueError('Negative sample count')
        canonical_count = (count + 1) // 2 if self.entries else count
        result = [('canonical', self._copy(self.canonical)) for _ in range(canonical_count)]
        for _ in range(count - canonical_count):
            i = int(torch.randint(len(self.entries), (1,), generator=self.generator))
            key, state = self.entries[i]
            result.append((key, self._copy(state)))
        order = torch.randperm(count, generator=self.generator).tolist()
        return [result[i] for i in order]

    def state_dict(self):
        return copy.deepcopy(dict(canonical=self.canonical, capacity=self.capacity,
            max_distance=self.max_distance, entries=self.entries,
            seen_ids=sorted(self.seen_ids), rng=self.generator.get_state()))

    def load_state_dict(self, state):
        if state['capacity'] != self.capacity or state['max_distance'] != self.max_distance:
            raise ValueError('RSI bounds changed on resume')
        if len(state['entries']) > self.capacity:
            raise ValueError('Oversized RSI bank')
        self.canonical = self._copy(state['canonical'])
        self.entries = [(k, self._copy(v)) for k, v in state['entries']]
        self.seen_ids = set(state['seen_ids'])
        self.generator.set_state(state['rng'].cpu())
