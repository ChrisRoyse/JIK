"""Past-mask updates with the unchanged checked-energy continuation state format."""
from model.checked_energy_continuation import CheckedEnergyContinuation
from model.native_past_training import update
from senses.contract import digest
from text.constellation_corpus import need


class NativePastContinuation(CheckedEnergyContinuation):
    def fresh(self, *, boundary=False):
        super().fresh(boundary=boundary)
        need(type(self) is NativePastContinuation, 'PAST_CONTINUATION_IMPLEMENTATION')

    def update(self, item):
        self.fresh(); need(self.step < len(self.census.documents), 'PLACEMENT_RESUME_FINISHED')
        need(type(item['document']) is int and item['document'] == self.census.documents[self.step],
             'PLACEMENT_RESUME_NEXT_DOCUMENT')
        actual = [sum(len(f[n]) for f in item['frames']) for n in self.census.roster]
        need(len(item['codes']) == int(self.census.targets[self.step])
             and actual == self.census.windows[self.step].tolist(), 'PLACEMENT_RESUME_ITEM_CENSUS')
        try:
            record, gradients, noise = update(self.model, self.optimizer, item, self.step,
                                               self.policy, target=self.target)
            value = dict(parent=self.chain, cursor=self.step, update=record)
            self.chain = digest(value); value['hash'] = self.chain; self.step += 1
            self.fresh(); return value, gradients, noise
        except BaseException:
            self.poisoned = True
            raise
