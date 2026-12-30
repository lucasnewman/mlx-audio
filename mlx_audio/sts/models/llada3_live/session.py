"""Per-call Thinker caches, protocol state and interruptible speech output."""

from collections import deque

import mlx.core as mx

from .delegation import DelegationCallback, DelegationWorker
from .protocol import DuplexProtocol, select_instruct, session_prompt
from .talker import SpeechStream, language_name

CHUNK_SAMPLES = 6400
# A state, up to five delivery tags, five ordinary tokens, turn end and chunk end.
MAX_REPLY = 13


class DuplexSession:
    def __init__(
        self,
        model,
        *,
        system_prompt=None,
        mode="ar",
        language="auto",
        text_only=False,
        capacity=32768,
        voice=None,
        instruct="",
        seed=None,
        temperature=None,
        top_k=None,
        top_p=None,
        max_talker_steps=None,
        on_delegation: DelegationCallback | None = None,
    ):
        if mode not in ("ar", "self_spec"):
            raise ValueError("Expected mode 'ar' or 'self_spec'")
        if not model.config.thinker:
            raise ValueError("Duplex sessions require the Thinker")
        self.model = model
        self.mode = mode
        self.text_only = text_only or not model.config.talker
        self.language = language
        self.instruct = instruct
        self.options = {
            "voice": voice,
            "seed": seed,
            "temperature": temperature,
            "top_k": top_k,
            "top_p": top_p,
            "max_talker_steps": max_talker_steps,
        }
        self.speech = None
        self.delegations = (
            DelegationWorker(on_delegation) if on_delegation is not None else None
        )
        self.speech_limited = False
        self.attributes = []
        self.seq = 0
        cfg = model.config.thinker
        self.protocol = DuplexProtocol(model.tokenizer, cfg)
        self.history = deque(maxlen=cfg["duplex"]["audio_left_context_chunks"])
        system = self.protocol.system_ids(session_prompt(system_prompt, cfg["duplex"]))
        self.length = len(system)
        self.reserve = MAX_REPLY + (
            model.thinker.block_size if mode == "self_spec" else 0
        )
        minimum = self.length + len(self.protocol.chunk_ids(True)[0]) + self.reserve
        if (
            not minimum
            <= capacity
            <= model.thinker.language_model.args.max_position_embeddings
        ):
            raise ValueError("Invalid context capacity for this prompt")
        self.capacity = capacity
        lm = model.thinker.language_model
        self.cache = lm.make_cache()
        lm.model(mx.array([system]), cache=self.cache)
        mx.async_eval(*[c.state for c in self.cache])

    def step(self, audio, *, prefix=""):
        """Consume one 400 ms mono 16 kHz chunk and optional task feedback."""
        if self.cache is None:
            raise RuntimeError("Duplex session closed")
        wave = mx.array(audio, dtype=mx.float32)
        if wave.shape != (CHUNK_SAMPLES,) or not mx.all(mx.isfinite(wave)).item():
            raise ValueError("Expected exactly 6400 finite samples at 16 kHz")
        # Let a spoken acknowledgement finish before prompting a new reply.
        # Explicit feedback takes precedence and leaves queued results intact.
        feedback = ""
        if (
            self.delegations is not None
            and not prefix
            and self.speech is None
            and not self.protocol.active
            and not self.protocol.depth
        ):
            feedback = self.delegations.poll()
        ids, start = self.protocol.chunk_ids(self.seq == 0, prefix or feedback)
        if self.length + len(ids) + self.reserve > self.capacity:
            raise ValueError("Context exhausted. Open a new session")
        try:
            thinker = self.model.thinker
            embeds = thinker.embed(ids)
            embeds[:, start : start + 5] = thinker.encode(wave, self.history)
            tokens = thinker.decode(
                embeds, self.cache, self.protocol.end, MAX_REPLY, self.mode
            )
            self.length += len(ids) + len(tokens)
            event = self.protocol.parse(tokens)
            event.update(seq=self.seq, cache_tokens=self.length, audio=None)
            if feedback:
                event["delegation_feedback"] = True
            self.seq += 1
            if event["protocol_errors"]:
                self.close()
                return event
            if self.delegations is not None:
                for request in event["delegations"]:
                    self.delegations.submit(request["content"])
            if not self.text_only:
                self._route(event)
                event["audio"] = self.read_audio(5)
            return event
        except Exception:
            # The encoder and recurrent caches may have advanced independently.
            self.close()
            raise

    def _route(self, event):
        if event["state"] == "listen":
            self.speech = None
            self.speech_limited = False
            self.attributes.clear()
            return
        if not self.speech_limited and event["state"] in ("response", "backchannel"):
            self.attributes.extend(event["attributes"])
            ids = event["text_token_ids"]
            if ids and (self.speech is None or self.speech.finished):
                self.speech = SpeechStream(
                    self.model,
                    language_name(self.language, event["text"]),
                    instruct=self.instruct or select_instruct(self.attributes),
                    **self.options,
                )
            if self.speech is not None and not self.speech.finished:
                # Use the matched byte-level mapping. Decoding each five-token
                # block to a string would corrupt split UTF-8 sequences.
                mapped = [q for token in ids for q in self.model._router[token]]
                self.speech.push(
                    mapped, final=event["turn_eos"] or event["delegation_started"]
                )
        if event["turn_eos"] or event["delegation_started"]:
            self.speech_limited = False
            self.attributes.clear()

    def read_audio(self, count=None):
        """Pull at most count frames, or drain the currently available speech."""
        frames = []
        while self.speech is not None and (count is None or len(frames) < count):
            frame = self.speech.next_frame()
            if self.speech.done:
                # A limit reached before the text turn ends must not restart
                # the same utterance when the next five tokens arrive.
                self.speech_limited = not self.speech.finished
                self.speech = None
            if frame is None:
                break
            frames.append(frame)
        return mx.concatenate(frames) if frames else None

    def close(self):
        if self.delegations is not None:
            self.delegations.close()
            self.delegations = None
        self.speech = self.cache = None
        self.history.clear()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()
