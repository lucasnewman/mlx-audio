"""Resolve public codecs on demand so loading Mimi only imports its dependencies."""

from . import models

__all__ = [
    "DAC",
    "EcapaTdnnBackbone",
    "EcapaSpeakerEmbeddingExtractor",
    "Encodec",
    "Mimi",
    "MiMoAudioTokenizer",
    "MossAudioTokenizer",
    "NemotronVoiceChatCodec",
    "StepAudio2Token2Wav",
    "Vocos",
]


def __getattr__(name):
    if name not in __all__:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    value = getattr(models, name)
    globals()[name] = value
    return value


def __dir__():
    return sorted(set(globals()) | set(__all__))
