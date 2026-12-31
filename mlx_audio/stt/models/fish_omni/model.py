"""Realtime1-Mini-Thinker speech-in, text-out generation."""

import time
from copy import deepcopy
from dataclasses import dataclass
from queue import Empty, SimpleQueue

import mlx.core as mx
import numpy as np

from mlx_audio.lm.generate import StreamingDetokenizer, generate_step
from mlx_audio.lm.sample_utils import make_sampler
from mlx_audio.stt.models.base import STTOutput

from .backbone import FishConfig, FishModel
from .encoder import BLOCK_FRAMES, HOP, N_FFT, OVERLAP, SAMPLE_RATE, log_mel, waveform

BLOCK_SAMPLES = BLOCK_FRAMES * HOP
AUDIO = "<|audio_start|><|audio_pad|><|audio_end|>"


@dataclass
class ModelConfig(FishConfig):
    fish_audio_frontend: dict
    audio_pad_token_id: int
    eos_token_id: int
    model_type: str = "fish_omni"

    def __post_init__(self):
        expected = {
            "sample_rate": SAMPLE_RATE,
            "n_fft": N_FFT,
            "win_length": N_FFT,
            "hop_length": HOP,
            "n_mels": 128,
            "mel_center": False,
            "pad_multiple": 640,
        }
        for key, value in expected.items():
            if self.fish_audio_frontend.get(key) != value:
                raise ValueError(f"Unsupported fish_audio_frontend setting for {key}")


@dataclass
class StreamingResult:
    text: str
    is_final: bool
    prompt_tokens: int
    generation_tokens: int
    start_time: float | None = None
    end_time: float | None = None
    language: str | None = None


class Model(FishModel):
    @classmethod
    def post_load_hook(cls, model, model_path):
        from transformers import TokenizersBackend

        model.tokenizer = TokenizersBackend.from_pretrained(
            model_path, local_files_only=True
        )
        return model

    def _prompt(self, prompt, system_prompt, history, tools, enable_thinking):
        # The supplied chat template accepts text content. Split around a single
        # marker so audio can be prefetched before its final length is known.
        messages = list(history or [])
        if system_prompt:
            messages.insert(0, {"role": "system", "content": system_prompt})
        content = AUDIO
        if prompt:
            content += "\n" + prompt
        messages.append({"role": "user", "content": content})
        ids = self.tokenizer.apply_chat_template(
            messages,
            tools=tools,
            add_generation_prompt=True,
            enable_thinking=enable_thinking,
            tokenize=True,
            return_dict=False,
        )
        marker = self.config.audio_pad_token_id
        if ids.count(marker) != 1:
            raise ValueError(
                "Expected exactly one audio placeholder in the chat template"
            )
        index = ids.index(marker)
        return ids[:index], ids[index + 1 :]

    def _continuation(self, spoken):
        # Render the actual template between successive audio inputs. Previous
        # assistant turns omit the generation prompt's empty thinking block.
        ids = self.tokenizer.apply_chat_template(
            [
                {"role": "user", "content": AUDIO},
                {"role": "assistant", "content": spoken},
                {"role": "user", "content": AUDIO},
            ],
            tokenize=True,
            return_dict=False,
        )
        marker = self.config.audio_pad_token_id
        first, second = (i for i, token in enumerate(ids) if token == marker)
        return ids[first + 1 : second]

    def create_streaming_session(
        self,
        *,
        prompt=None,
        system_prompt=None,
        history=None,
        tools=None,
        enable_thinking=True,
        max_tokens=1024,
        temperature=0.0,
        top_p=0.9,
        top_k=30,
    ):
        prefix, suffix = self._prompt(
            prompt, system_prompt, history, tools, enable_thinking
        )
        sampler = make_sampler(temp=temperature, top_p=top_p, top_k=top_k)
        return ThinkerSession(
            self, prefix, suffix, sampler, max_tokens, enable_thinking
        )

    def generate(
        self,
        audio,
        *,
        prompt=None,
        system_prompt=None,
        history=None,
        tools=None,
        enable_thinking=True,
        max_tokens=1024,
        temperature=0.0,
        top_p=0.9,
        top_k=30,
        stream=False,
        verbose=False,
        **kwargs,
    ):
        """Answer an utterance, optionally yielding incremental reply text."""
        start = time.perf_counter()
        session = self.create_streaming_session(
            prompt=prompt,
            system_prompt=system_prompt,
            history=history,
            tools=tools,
            enable_thinking=enable_thinking,
            max_tokens=max_tokens,
            temperature=temperature,
            top_p=top_p,
            top_k=top_k,
        )
        session.feed(audio)
        session.close()

        def results():
            while not session.done:
                for text in session.step(max_decode_tokens=1):
                    yield StreamingResult(
                        text, False, session.prompt_tokens, session.generation_tokens
                    )
            yield StreamingResult(
                "", True, session.prompt_tokens, session.generation_tokens
            )

        if stream:
            return results()
        text = "".join(item.text for item in results())
        end = time.perf_counter()
        return STTOutput(
            text=text.strip(),
            prompt_tokens=session.prompt_tokens,
            generation_tokens=session.generation_tokens,
            total_tokens=session.prompt_tokens + session.generation_tokens,
            total_time=end - start,
            prompt_tps=session.prompt_tokens / (session.first_token_time - start),
            generation_tps=(session.generation_tokens - 1)
            / (end - session.first_token_time),
        )


class ThinkerSession:
    """Prefill each audio block once. Closing the user turn starts reply decoding."""

    input_sample_rate = SAMPLE_RATE

    def __init__(self, model, prefix, suffix, sampler, max_tokens, enable_thinking):
        if max_tokens < 1:
            raise ValueError("max_tokens must be positive")
        self.model = model
        self.prefix = prefix
        self.suffix = suffix
        self.sampler = sampler
        self.max_tokens = max_tokens
        self.enable_thinking = enable_thinking
        self._thinking = enable_thinking
        self._started_reply = False
        self._end_think = model.tokenizer.convert_tokens_to_ids("</think>")
        self._detokenizer = StreamingDetokenizer(model.tokenizer)
        self._audio_cache = model.audio_encoder.make_cache()
        self._cache = model.language_model.make_cache()
        self._queue = SimpleQueue()
        self._closed = False
        self._pcm = np.empty(0, dtype=np.float32)
        self._decoder = None
        self._context = None
        self.prompt_tokens = 0
        self.generation_tokens = 0
        self.first_token_time = None
        self.done = False

    def feed(self, samples):
        """Queue mono PCM without running the model on the producer thread."""
        if self._closed:
            raise RuntimeError("Cannot feed a closed session")
        self._queue.put(waveform(samples))

    def close(self):
        if not self._closed:
            self._closed = True
            self._queue.put(None)

    def draft(self):
        """Decode a tentative ending without padding or closing the live input."""
        if self._closed:
            raise RuntimeError("Cannot draft from a closed session")
        self._consume_audio()
        branch = ThinkerSession(
            self.model,
            self.prefix,
            self.suffix,
            self.sampler,
            self.max_tokens,
            self.enable_thinking,
        )
        branch.prompt_tokens = self.prompt_tokens
        branch._pcm = self._pcm
        # MLX arrays share storage until written. The recurrent state, KV
        # offsets and rotating audio cache must advance independently.
        branch._cache = deepcopy(self._cache)
        branch._audio_cache = deepcopy(self._audio_cache)
        branch.close()
        branch._consume_audio()
        # Save the user side before the decoder consumes the generation prompt
        # or runs ahead of the audio that actually reaches the speakers.
        branch._context = deepcopy(branch._cache)
        return branch

    def next_turn(self, spoken):
        """Continue an audio-only conversation with the audible assistant text."""
        if self._context is None:
            raise RuntimeError("Only a draft can be continued")
        session = ThinkerSession(
            self.model,
            self.model._continuation(spoken),
            self.suffix,
            self.sampler,
            self.max_tokens,
            self.enable_thinking,
        )
        session._cache, self._context = self._context, None
        return session

    def cancel(self):
        if self._decoder is not None:
            self._decoder.close()
        self.done = True

    def _prefill(self, pcm):
        encoder = self.model.audio_encoder
        embeddings = encoder(log_mel(pcm), cache=self._audio_cache)
        lm = self.model.language_model.model
        if self.prompt_tokens == 0:
            prefix = lm.embed_tokens(mx.array([self.prefix]))
            embeddings = mx.concatenate(
                [prefix, embeddings.astype(prefix.dtype)], axis=1
            )
        lm(None, input_embeddings=embeddings, cache=self._cache)
        mx.eval([state.state for state in self._cache])
        self.prompt_tokens += embeddings.shape[1]

    def _consume_audio(self):
        chunks = [self._pcm]
        final = False
        while True:
            try:
                chunk = self._queue.get_nowait()
            except Empty:
                break
            if chunk is None:
                final = True
                break
            chunks.append(chunk)
        if not final and len(chunks) == 1:
            return
        pcm = np.concatenate(chunks) if len(chunks) > 1 else chunks[0]
        # Keep the last 240 samples at each boundary for the next STFT.
        while len(pcm) >= BLOCK_SAMPLES + OVERLAP:
            self._prefill(pcm[: BLOCK_SAMPLES + OVERLAP])
            pcm = pcm[BLOCK_SAMPLES:]
        if not final:
            self._pcm = pcm.copy()
            return
        if not len(pcm):
            raise ValueError("Expected nonempty audio")
        multiple = self.model.config.fish_audio_frontend["pad_multiple"]
        self._prefill(np.pad(pcm, (0, -len(pcm) % multiple)))
        self._pcm = None
        self._audio_cache = None
        self.prompt_tokens += len(self.suffix)
        self._decoder = generate_step(
            mx.array(self.suffix),
            self.model.language_model,
            prompt_cache=self._cache,
            sampler=self.sampler,
            max_tokens=self.max_tokens,
        )

    def step(self, *, max_decode_tokens=4):
        if max_decode_tokens < 1:
            raise ValueError("max_decode_tokens must be positive")
        if self.done:
            return []
        if self._decoder is None:
            self._consume_audio()
            if self._decoder is None:
                return []

        deltas = []
        for _ in range(max_decode_tokens):
            token, _ = next(self._decoder)
            if self.first_token_time is None:
                self.first_token_time = time.perf_counter()
            self.generation_tokens += 1
            eos = token == self.model.config.eos_token_id
            if self._thinking:
                if token == self._end_think:
                    self._thinking = False
            elif not eos:
                self._detokenizer.add_token(token)
            self.done = eos or self.generation_tokens == self.max_tokens
            if self.done:
                self._detokenizer.finalize()
                self._decoder.close()
            text = self._detokenizer.last_segment
            if not self._started_reply:
                text = text.lstrip()
            if text:
                self._started_reply = True
                deltas.append(text)
            if self.done:
                break
        return deltas
