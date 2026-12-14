"""Streaming turn rules adapted from Fish Audio's Apache-2.0 decode_chain.py."""

from dataclasses import dataclass

SILENT = "<|background_user_silent|>"
SPEAK = "<|background_user_speak|>"
THIRD_PARTY = "<|background_third_party|>"
TAKEN = "<|user_turn_taken|>"
BACKCHANNEL = "<|user_backchannel|>"
EAGER = "<|user_turn_end_eager|>"
RESUMED = "<|user_turn_resumed|>"
END = "<|user_turn_end|>"

BACKGROUND = (SILENT, SPEAK, THIRD_PARTY)
VOICE = (SPEAK, TAKEN, BACKCHANNEL, RESUMED)
FALLBACK = {
    TAKEN: SPEAK,
    BACKCHANNEL: SPEAK,
    EAGER: SILENT,
    RESUMED: SPEAK,
    END: SILENT,
}


@dataclass
class DecodeConfig:
    theta: float = 0.6
    theta_ev: float = 0.2
    tol: int = 2
    voice_rearm: tuple[str, ...] = (EAGER,)
    k_confirm: int = 2
    confirm_extra_chunks: int = 1
    max_silent_chunks: int = 6
    soft_reset_chunks: int = 906
    hard_reset_chunks: int = 2000
    reset_quiet_chunks: int = 6


class Aggregator:
    """Pool event probabilities over two chunks and debounce repeated events."""

    def __init__(self, config: DecodeConfig):
        self.config = config
        self.previous = {}
        self.last = {}
        self.index = 0

    def step(self, raw, probs):
        cfg = self.config
        candidates = []
        for event in FALLBACK:
            probability = probs[event]
            score = probability + self.previous.get(event, 0)
            if event in self.last and self.index - self.last[event] <= cfg.tol:
                if probability >= cfg.theta_ev:
                    self.last[event] = self.index
            elif score >= cfg.theta:
                candidates.append((score, probability, event))

        if candidates:
            token = max(candidates)[2]
            self.last[token] = self.index
        else:
            token = FALLBACK.get(raw, raw)
        if token in VOICE:
            for event in cfg.voice_rearm:
                if event != token:
                    self.last.pop(event, None)
        self.previous = probs
        self.index += 1
        return token


class TurnState:
    """Confirm eager endings, cancel on resumed speech and enforce silence timeouts."""

    def __init__(self, config: DecodeConfig):
        self.config = config
        self.active = False
        self.heard_voice = False
        self.silence = 0
        self.pending = None

    def _commit(self):
        self.active = False
        self.heard_voice = False
        self.silence = 0
        self.pending = None
        return END

    def step(self, token):
        if token in VOICE:
            self.heard_voice = True
            self.silence = 0
        if not self.active:
            if token in (TAKEN, RESUMED):
                self.active = True
                return SPEAK if token == RESUMED else token
            if token not in (EAGER, END):
                return token
            if not self.heard_voice:
                return SILENT
            self.active = True

        if token == END:
            return self._commit()
        if self.pending is not None:
            if token in VOICE:
                self.pending = None
                return RESUMED
            self.pending += 1
            if self.pending >= self.config.k_confirm + self.config.confirm_extra_chunks:
                return self._commit()
            return SILENT if token == EAGER else token
        if token == EAGER:
            self.pending = 0
        elif token in VOICE:
            return SPEAK
        else:
            self.silence += 1
            limit = self.config.max_silent_chunks
            if limit and self.silence >= limit:
                return self._commit()
        return token
