import numpy as np
from sentence_transformers import SentenceTransformer  # type: ignore

from infinity_emb.args import EngineArgs
from infinity_emb.transformer.embedder.optimum import OptimumEmbedder


def test_embedder_optimum(size="large"):
    model = OptimumEmbedder(
        engine_args=EngineArgs(model_name_or_path=f"Xenova/bge-{size}-en-v1.5", device="cpu")
    )
    st_model = SentenceTransformer(model_name_or_path=f"BAAI/bge-{size}-en-v1.5", device="cpu")

    sentences = ["This is awesome.", "I am depressed."]

    encode_pre = model.encode_pre(sentences)
    encode_core = model.encode_core(encode_pre)
    embeds = model.encode_post(encode_core)

    embeds_orig = st_model.encode(sentences)

    assert len(embeds) == len(sentences)

    for r, e in zip(embeds, embeds_orig):
        cosine_sim = np.dot(r, e) / (np.linalg.norm(e) * np.linalg.norm(r))
        assert cosine_sim > 0.94
    np.testing.assert_allclose(embeds, embeds_orig, atol=0.25)


def test_embedder_optimum_xlm_roberta_long_input(tmp_path):
    """XLM-R has 514 position embeddings but only 512 usable tokens.
    Inputs longer than 512 tokens must be truncated, not crash ONNX Runtime."""
    import torch
    from optimum.onnxruntime import ORTModelForFeatureExtraction  # type: ignore
    from transformers import AutoTokenizer, XLMRobertaConfig, XLMRobertaModel  # type: ignore

    tokenizer = AutoTokenizer.from_pretrained("FacebookAI/xlm-roberta-base")
    config = XLMRobertaConfig(
        vocab_size=len(tokenizer),
        hidden_size=32,
        num_hidden_layers=2,
        num_attention_heads=2,
        intermediate_size=37,
        max_position_embeddings=514,
        pad_token_id=tokenizer.pad_token_id,
    )
    torch.manual_seed(0)
    reference = XLMRobertaModel(config).eval()
    reference.save_pretrained(tmp_path / "pt")
    tokenizer.save_pretrained(tmp_path / "pt")
    ORTModelForFeatureExtraction.from_pretrained(tmp_path / "pt", export=True).save_pretrained(
        tmp_path / "onnx"
    )
    tokenizer.save_pretrained(tmp_path / "onnx")

    model = OptimumEmbedder(
        engine_args=EngineArgs(
            model_name_or_path=str(tmp_path / "onnx"), device="cpu", pooling_method="cls"
        )
    )
    sentences = ["hello " * 600, "a short sentence"]
    embeds = model.encode_post(model.encode_core(model.encode_pre(sentences)))

    features = tokenizer(sentences, padding=True, truncation=True, return_tensors="pt")
    assert features["input_ids"].shape[1] == 512
    with torch.no_grad():
        expected = reference(**features).last_hidden_state[:, 0]
    expected = torch.nn.functional.normalize(expected, dim=-1).numpy()
    np.testing.assert_allclose(embeds, expected, atol=1e-4)
