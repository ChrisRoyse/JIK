"""Share repeated saved-tensor wrappers without sharing or changing graph edges.

The reference guard counts backing bytes; this additionally avoids allocating a
detached Tensor and SavedTensor object for every use of the same live tensor.
Weak references prevent this index from retaining an otherwise released graph.
"""
import weakref

from model.saved_gradient_storage import SavedStorage


class SharedSavedStorage(SavedStorage):
    def __init__(self, allowance, device):
        super().__init__(allowance, device)
        self.saved = weakref.WeakValueDictionary()
        self.reused = self.created = self.peak_wrappers = 0

    def pack(self, tensor):
        key = (id(tensor), tensor._version)
        prior = self.saved.get(key)
        if prior is not None and prior.origin() is tensor:
            self.packs += 1
            self.reused += 1
            return prior
        value = super().pack(tensor)
        value.origin = weakref.ref(tensor)
        self.saved[key] = value
        self.created += 1
        self.peak_wrappers = max(self.peak_wrappers, len(self.saved))
        return value

    def report(self):
        return dict(super().report(), wrapper_creations=self.created,
                    wrapper_reuses=self.reused, peak_wrappers=self.peak_wrappers,
                    remaining_wrappers=len(self.saved))
