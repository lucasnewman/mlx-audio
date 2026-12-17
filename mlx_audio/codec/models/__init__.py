import importlib

_EXPORTS = {
    "DAC": "descript",
    "EcapaTdnnBackbone": "ecapa_tdnn",
    "EcapaSpeakerEmbeddingExtractor": "ecapa_tdnn",
    "Encodec": "encodec",
    "Mimi": "mimi",
    "MiMoAudioTokenizer": "mimo_audio_tokenizer",
    "MossAudioTokenizer": "moss_audio_tokenizer",
    "NemotronVoiceChatCodec": "nemotron_voicechat",
    "SNAC": "snac",
    "StepAudio2Token2Wav": "stepaudio2",
    "Vocos": "vocos",
}
__all__ = list(_EXPORTS)


def __getattr__(name):
    if name in _EXPORTS.values():
        return importlib.import_module(f"{__name__}.{name}")
    if name not in _EXPORTS:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    module = importlib.import_module(f"{__name__}.{_EXPORTS[name]}")
    value = getattr(module, name)
    globals()[name] = value
    return value


def __dir__():
    return sorted(set(globals()) | set(__all__) | set(_EXPORTS.values()))
