"""Optional RFC 3629 byte selection; structural validity is not semantic validity.

The eight states permit every Unicode scalar, including noncharacters and NUL.
No normalization, character replacement, reference text or length limit is used.
The caller must record both raw and constrained choices and evaluate new rollouts.
"""
import torch

BOS, EOS, VOCABULARY = 256, 257, 258
GRAMMAR = 'rfc3629-utf8-v1'


def require(ok, code):
    if not ok:
        raise ValueError('MNLM_UTF8_SELECTION_'+code)


def transition(state, token):
    """Return the next DFA state, or -1 for an illegal symbol."""
    if not (type(state) is int and 0 <= state < 8 and type(token) is int):
        return -1
    if token == EOS:
        return 0 if state == 0 else -1
    if state:
        low, high, after = ((0x80, 0xbf, 0), (0x80, 0xbf, 1),
                           (0x80, 0xbf, 2), (0xa0, 0xbf, 1),
                           (0x80, 0x9f, 1), (0x90, 0xbf, 2),
                           (0x80, 0x8f, 2))[state-1]
        return after if low <= token <= high else -1
    if 0 <= token <= 0x7f:
        return 0
    if 0xc2 <= token <= 0xdf:
        return 1
    if token == 0xe0:
        return 4
    if 0xe1 <= token <= 0xec or 0xee <= token <= 0xef:
        return 2
    if token == 0xed:
        return 5
    if token == 0xf0:
        return 6
    if 0xf1 <= token <= 0xf3:
        return 3
    return 7 if token == 0xf4 else -1


TRANSITIONS = tuple(tuple(transition(s, t) for t in range(VOCABULARY))
                    for s in range(8))


class Utf8Selection:
    """Resident masks on the logits device; reset state at each atom boundary."""
    def __init__(self, device):
        self.allowed = torch.tensor([[v >= 0 for v in row] for row in TRANSITIONS],
                                    dtype=torch.bool, device=device)
        self.reset()

    def reset(self):
        self.state = 0
        self.bytes = 0
        self.closed = False

    def select(self, logits):
        require(not self.closed, 'CLOSED')
        require(isinstance(logits, torch.Tensor) and logits.shape == (VOCABULARY,)
                and logits.dtype == torch.float32 and logits.device == self.allowed.device,
                'LOGITS_CONTRACT')
        require(bool(logits.isfinite().all()), 'NONFINITE')
        before = self.state
        # masked_fill returns a new tensor: retained raw evidence is unchanged.
        chosen = logits.masked_fill(~self.allowed[before], -torch.inf)
        raw, token = torch.stack((logits.argmax(), chosen.argmax())).tolist()
        self.state = TRANSITIONS[before][token]
        require(self.state >= 0, 'TRANSITION')
        self.closed = token == EOS
        status = ('empty_refusal' if self.bytes == 0 else 'atom_eos') if self.closed else 'byte'
        if not self.closed:
            self.bytes += 1
        return dict(grammar=GRAMMAR, raw_token=raw, token=token, changed=raw != token,
                    state_before=before, state_after=self.state, status=status,
                    bytes=self.bytes, semantic_validity_established=False)
