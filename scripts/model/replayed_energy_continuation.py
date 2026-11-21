"""Checked continuation with a process-owned, non-parametric replay cache."""
from model.checked_energy_continuation import CheckedEnergyContinuation
from model import replayed_energy_score as replay
from text.constellation_corpus import need


class ReplayedEnergyContinuation(CheckedEnergyContinuation):
    def __init__(self, *args, owner, events):
        self.replay_owner, self.replay_events = owner, events
        need(type(owner) is replay.ReplayedEnergy, 'REPLAY_CONTINUATION_OWNER_TYPE')
        super().__init__(*args)
        self.record('initial')

    def fresh(self, *, boundary=False):
        super().fresh(boundary=boundary)
        need(type(self) is ReplayedEnergyContinuation, 'REPLAY_CONTINUATION_CLASS')
        need(self.replay_owner.backend == ('cuda' if self.device == 'cuda' else 'cpu_proof'),
             'REPLAY_CONTINUATION_DEVICE')
        need(not self.replay_owner.closed and not self.replay_owner.poisoned,
             'REPLAY_CONTINUATION_CLOSED')
        need(replay.ACTIVE and replay.forecaster.energy_loss is self.replay_owner,
             'REPLAY_CONTINUATION_OWNER')

    def record(self, kind):
        self.replay_events.append(dict(architecture=self.binding['architecture'], kind=kind,
            step=self.step, model=type(self.model).__name__, continuation=type(self).__name__))

    def restore(self, *args, **kwargs):
        result = super().restore(*args, **kwargs)
        self.record('restore')
        return result

    def reopen(self, *args, **kwargs):
        super().reopen(*args, **kwargs)
        self.record('reopen')

    def update(self, item):
        before = self.replay_owner.counts['backwards']
        result = super().update(item)
        try:
            need(self.replay_owner.counts['backwards'] > before, 'REPLAY_CONTINUATION_UNUSED')
            return result
        except BaseException:
            self.poisoned = True
            raise
