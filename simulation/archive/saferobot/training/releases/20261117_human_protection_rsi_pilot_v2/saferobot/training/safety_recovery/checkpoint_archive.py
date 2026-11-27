"""Immutable checkpoint filenames and append-only evidence index (no simulator)."""
from __future__ import annotations
import hashlib
import json
from pathlib import Path


class CheckpointArchive:
    def __init__(self, output, metadata):
        self.output=Path(output);self.output.mkdir(parents=True,exist_ok=True)
        self.metadata=metadata
        self.index=self.output/'checkpoint_index.jsonl'
        self.records=[]
        if self.index.exists():
            self.records=[json.loads(line) for line in self.index.read_text().splitlines() if line]
            if any(r['metadata']!=metadata for r in self.records):
                raise ValueError('Existing archive belongs to different source/input schema')

    def reserve(self, requested):
        requested=Path(requested)
        if requested.parent.resolve()!=self.output.resolve():
            raise ValueError('Checkpoint must stay in run output')
        candidate=requested;version=0
        while True:
            try:
                with candidate.open('xb'):pass
                return candidate
            except FileExistsError:
                version+=1;candidate=requested.with_name(f'{requested.stem}__save{version:04d}{requested.suffix}')

    def record(self, path, *, iteration, samples, optimizer_updates, episodes, bank_size, stage):
        path=Path(path)
        row=dict(ordinal=len(self.records),path=str(path.resolve()),
            sha256=hashlib.sha256(path.read_bytes()).hexdigest(),metadata=self.metadata,
            iteration_label=int(iteration),cumulative_samples=int(samples),
            cumulative_optimizer_updates=int(optimizer_updates),episode_statistics=episodes,
            rsi_bank_size=int(bank_size),stage=stage,
            visualization_label='Simulated exploration',
            evidence_scope='Training statistics, not a checkpoint evaluation or a biological brain. Failures remain failures.')
        with self.index.open('a') as stream:
            stream.write(json.dumps(row,allow_nan=False)+'\n');stream.flush()
        self.records.append(row)
        return row


def bank_size(training_state):
    if not isinstance(training_state,dict):return 0
    bank=training_state.get('bank')
    if not isinstance(bank,dict):return 0
    # Env may save EpisodeRSIRuntime (nested bank) or RecoveryBank directly.
    bank=bank.get('bank',bank)
    return len(bank.get('entries',[]))
