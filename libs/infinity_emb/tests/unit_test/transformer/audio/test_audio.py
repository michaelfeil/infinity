import io

import numpy as np
import pytest
import soundfile as sf  # type: ignore
import torch
from transformers import ClapConfig, ClapModel, ClapProcessor  # type: ignore

from infinity_emb.args import EngineArgs
from infinity_emb.transformer.audio.torch import TorchAudioModel


def test_clap_like_model(audio_sample):
    model_name = pytest.DEFAULT_AUDIO_MODEL
    model = TorchAudioModel(engine_args=EngineArgs(model_name_or_path=model_name))
    raw_bytes = audio_sample[0].content
    data, samplerate = sf.read(io.BytesIO(raw_bytes))

    assert samplerate == model.sampling_rate
    inputs = ["a sound of a cat", data, "a sound of a cat", data]

    embeddings = model.encode_post(model.encode_core(model.encode_pre(inputs)))

    assert isinstance(embeddings, list)
    assert isinstance(embeddings[0], np.ndarray)
    assert len(embeddings) == len(inputs)
    embeddings = torch.tensor(embeddings)

    model = ClapModel.from_pretrained(model_name)
    processor = ClapProcessor.from_pretrained(model_name)

    inputs_clap = processor(
        text=["a sound of a cat"],
        audios=[data],
        return_tensors="pt",
        padding=True,
        sampling_rate=48000,
    )

    outputs = model(**inputs_clap)

    torch.testing.assert_close(
        outputs.text_embeds[0], embeddings[0], check_dtype=False, rtol=0, atol=1e-4
    )
    torch.testing.assert_close(
        outputs.audio_embeds[0], embeddings[1], check_dtype=False, rtol=0, atol=1e-3
    )

    torch.testing.assert_close(embeddings[0], embeddings[2])


def _tiny_clap(path, enable_fusion: bool) -> str:
    """Saves a small random CLAP checkpoint whose audio tower matches the
    shapes produced by the CLAP feature extractor."""
    src = "hf-internal-testing/tiny-random-ClapModel"
    config = ClapConfig.from_pretrained(src)
    audio = config.audio_config
    audio.num_mel_bins = 64
    audio.spec_size = 256
    audio.patch_size = 4
    audio.patch_stride = [4, 4]
    audio.window_size = 8
    audio.depths = [1, 1, 1, 1]
    audio.patch_embeds_hidden_size = 16
    audio.hidden_size = 128
    audio.num_attention_heads = [1, 2, 4, 8]
    audio.enable_fusion = enable_fusion
    torch.manual_seed(0)
    ClapModel(config).eval().save_pretrained(path)
    processor = ClapProcessor.from_pretrained(src)
    processor.feature_extractor.truncation = "fusion" if enable_fusion else "rand_trunc"
    processor.save_pretrained(path)
    return str(path)


@pytest.mark.parametrize("enable_fusion", [True, False])
def test_clap_fused_audio_matches_transformers(tmp_path, enable_fusion):
    model_path = _tiny_clap(tmp_path / "clap", enable_fusion=enable_fusion)
    model = TorchAudioModel(engine_args=EngineArgs(model_name_or_path=model_path))
    sr = model.sampling_rate
    t = np.arange(sr * 12) / sr
    # one clip shorter and one clip longer than the 10s CLAP window
    short_clip = np.sin(2 * np.pi * 440 * t[: sr * 2]).astype(np.float32)
    long_clip = np.sin(2 * np.pi * 220 * t).astype(np.float32)
    inputs = [short_clip, "a sound of a beep", long_clip]

    np.random.seed(0)
    embeddings = model.encode_post(model.encode_core(model.encode_pre(inputs)))
    assert len(embeddings) == len(inputs)

    reference = ClapModel.from_pretrained(model_path).eval()
    processor = ClapProcessor.from_pretrained(model_path)
    np.random.seed(0)
    features = processor(
        audios=[short_clip, long_clip], return_tensors="pt", padding=True, sampling_rate=sr
    )
    with torch.no_grad():
        expected = reference.get_audio_features(**features)
    expected = torch.nn.functional.normalize(expected, dim=-1)

    torch.testing.assert_close(torch.tensor(embeddings[0]), expected[0], atol=1e-4, rtol=0)
    torch.testing.assert_close(torch.tensor(embeddings[2]), expected[1], atol=1e-4, rtol=0)
