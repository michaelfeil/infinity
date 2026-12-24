"""CLIP-style trust_remote_code models with a flat config.

Such checkpoints have no `vision_config` and no `architectures` in config.json,
ship a tokenizer and an image processor without a processor class, use a
variable-resolution image processor (one tensor per image), and may keep a
float32 scalar parameter ahead of lower-precision towers.
"""

import json
import textwrap

import numpy as np
import pytest
import torch
from PIL import Image  # type: ignore
from tokenizers import Tokenizer, models, pre_tokenizers  # type: ignore
from transformers import AutoConfig, AutoModel, PreTrainedTokenizerFast  # type: ignore

from infinity_emb.args import EngineArgs
from infinity_emb.inference.select_model import get_engine_type_from_config
from infinity_emb.primitives import Device, Dtype
from infinity_emb.transformer.utils import ImageEmbedEngine
from infinity_emb.transformer.vision.torch_vision import TIMM

CONFIGURATION = """
from transformers import PretrainedConfig


class FlatClipConfig(PretrainedConfig):
    model_type = "flat_clip"

    def __init__(self, vocab_size=16, hidden=8, tower_dtype="float32", **kwargs):
        self.vocab_size = vocab_size
        self.hidden = hidden
        self.tower_dtype = tower_dtype
        super().__init__(**kwargs)
"""

MODELING = """
import torch
from torch import nn
from transformers import PreTrainedModel

from .configuration_flat_clip import FlatClipConfig


class VisionTower(nn.Module):
    def __init__(self, hidden):
        super().__init__()
        self.patch = nn.Conv2d(3, hidden, kernel_size=4, stride=4)

    def forward(self, pixel_values):
        return self.patch(pixel_values).mean(dim=(-2, -1))


class FlatClipModel(PreTrainedModel):
    config_class = FlatClipConfig

    def __init__(self, config):
        super().__init__(config)
        # float32 scalar registered first, so model.dtype reports float32
        self.logit_scale = nn.Parameter(torch.tensor(2.6592))
        self.vision_model = VisionTower(config.hidden)
        self.text_model = nn.Embedding(config.vocab_size, config.hidden)
        tower_dtype = getattr(torch, config.tower_dtype)
        self.vision_model.to(tower_dtype)
        self.text_model.to(tower_dtype)

    def _init_weights(self, module):
        pass

    def get_text_features(self, input_ids, attention_mask=None):
        return self.text_model(input_ids).mean(dim=1)

    def get_image_features(self, pixel_values):
        if isinstance(pixel_values, torch.Tensor):
            return self.vision_model(pixel_values)
        return torch.cat([self.vision_model(p.unsqueeze(0)) for p in pixel_values])
"""

IMAGE_PROCESSING = """
import numpy as np
import torch
from transformers.image_processing_utils import BaseImageProcessor, BatchFeature


class FlatClipImageProcessor(BaseImageProcessor):
    model_input_names = ["pixel_values"]

    def preprocess(self, images, return_tensors=None, **kwargs):
        if not isinstance(images, (list, tuple)):
            images = [images]
        pixel_values = []
        for image in images:
            # no resize: images of different sizes give tensors of
            # different shapes
            array = np.asarray(image.convert("RGB"), dtype=np.float32) / 255.0
            pixel_values.append(torch.from_numpy(array).permute(2, 0, 1).contiguous())
        return BatchFeature(data={"pixel_values": pixel_values})
"""


def _write_tokenizer(path):
    vocab = {"[PAD]": 0, "[UNK]": 1, "a": 2, "photo": 3, "of": 4, "cat": 5, "dog": 6}
    tok = Tokenizer(models.WordLevel(vocab=vocab, unk_token="[UNK]"))
    tok.pre_tokenizer = pre_tokenizers.Whitespace()
    PreTrainedTokenizerFast(
        tokenizer_object=tok, unk_token="[UNK]", pad_token="[PAD]", model_max_length=32
    ).save_pretrained(path)


def _make_model(path, tower_dtype: str):
    (path / "configuration_flat_clip.py").write_text(textwrap.dedent(CONFIGURATION))
    (path / "modeling_flat_clip.py").write_text(textwrap.dedent(MODELING))
    (path / "image_processing_flat_clip.py").write_text(textwrap.dedent(IMAGE_PROCESSING))
    auto_map = {
        "AutoConfig": "configuration_flat_clip.FlatClipConfig",
        "AutoModel": "modeling_flat_clip.FlatClipModel",
        "AutoImageProcessor": "image_processing_flat_clip.FlatClipImageProcessor",
    }
    (path / "config.json").write_text(
        json.dumps({"model_type": "flat_clip", "tower_dtype": tower_dtype, "auto_map": auto_map})
    )
    (path / "preprocessor_config.json").write_text(
        json.dumps(
            {
                "image_processor_type": "FlatClipImageProcessor",
                "auto_map": {"AutoImageProcessor": auto_map["AutoImageProcessor"]},
            }
        )
    )
    config = AutoConfig.from_pretrained(path, trust_remote_code=True)
    model = AutoModel.from_config(config, trust_remote_code=True)
    model.save_pretrained(path)
    # save_pretrained adds "architectures"; restore the flat config
    (path / "config.json").write_text(
        json.dumps({"model_type": "flat_clip", "tower_dtype": tower_dtype, "auto_map": auto_map})
    )
    _write_tokenizer(path)
    return str(path)


def _engine_args(model_path: str) -> EngineArgs:
    return EngineArgs(
        model_name_or_path=model_path,
        trust_remote_code=True,
        device=Device.cpu,
        dtype=Dtype.float32,
        model_warmup=False,
    )


def test_flat_config_selects_image_engine(tmp_path):
    model_path = _make_model(tmp_path, "float32")
    assert get_engine_type_from_config(_engine_args(model_path)) == ImageEmbedEngine.torch


@pytest.mark.parametrize("tower_dtype", ["float32", "bfloat16"])
def test_flat_config_text_and_variable_size_images(tmp_path, tower_dtype):
    model_path = _make_model(tmp_path, tower_dtype)
    model = TIMM(engine_args=_engine_args(model_path))

    assert model._pixel_dtype == getattr(torch, tower_dtype)

    inputs = [
        "a photo of a cat",
        Image.new("RGB", (32, 16), color="red"),
        "a photo of a dog",
        Image.new("RGB", (16, 24), color="blue"),
    ]
    embeddings = model.encode_post(model.encode_core(model.encode_pre(inputs)))

    assert len(embeddings) == len(inputs)
    for embedding in embeddings:
        assert isinstance(embedding, np.ndarray)
        assert embedding.shape == (8,)
        assert np.isfinite(embedding).all()
