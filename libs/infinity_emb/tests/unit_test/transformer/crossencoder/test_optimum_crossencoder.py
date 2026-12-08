import numpy as np
from sentence_transformers import CrossEncoder  # type: ignore

from infinity_emb.args import EngineArgs
from infinity_emb.transformer.crossencoder.optimum import OptimumCrossEncoder


def test_crossencoder():
    model = OptimumCrossEncoder(
        engine_args=EngineArgs(
            model_name_or_path="Xenova/bge-reranker-base",
            device="cpu",
        )
    )

    query = "Where is Paris?"
    documents = [
        "Paris is the capital of France.",
        "Berlin is the capital of Germany.",
        "You can now purchase my favorite dish",
    ]

    query_docs = [(query, doc) for doc in documents]

    encode_pre = model.encode_pre(query_docs)
    encode_core = model.encode_core(encode_pre)
    rankings = model.encode_post(encode_core)

    assert len(rankings) == 3
    assert rankings[0] > rankings[1] > rankings[2]


def test_patched_crossencoder_vs_sentence_transformers():
    model = OptimumCrossEncoder(
        engine_args=EngineArgs(
            model_name_or_path="mixedbread-ai/mxbai-rerank-xsmall-v1",
            device="cpu",
        )
    )
    model_unpatched = CrossEncoder("mixedbread-ai/mxbai-rerank-xsmall-v1")

    query = "Where is Paris?"
    documents = [
        "Paris is the capital of France.",
        "Berlin is the capital of Germany.",
        "You can now purchase my favorite dish",
    ]

    query_docs = [(query, doc) for doc in documents]

    encode_pre = model.encode_pre(query_docs)
    encode_core = model.encode_core(encode_pre)
    rankings = model.encode_post(encode_core)
    rankings_sigmoid = 1 / (1 + np.exp(-np.array(rankings)))

    rankings_unpatched = model_unpatched.predict(query_docs)

    np.testing.assert_allclose(rankings_sigmoid, rankings_unpatched, rtol=0.04, atol=0.04)


def test_crossencoder_xlm_roberta_long_input(tmp_path):
    """XLM-R rerankers (e.g. bge-reranker-base) have 514 position embeddings but
    only 512 usable tokens. Long documents must be truncated, not crash."""
    import torch
    from optimum.onnxruntime import ORTModelForSequenceClassification  # type: ignore
    from transformers import (  # type: ignore
        AutoTokenizer,
        XLMRobertaConfig,
        XLMRobertaForSequenceClassification,
    )

    tokenizer = AutoTokenizer.from_pretrained("FacebookAI/xlm-roberta-base")
    config = XLMRobertaConfig(
        vocab_size=len(tokenizer),
        hidden_size=32,
        num_hidden_layers=2,
        num_attention_heads=2,
        intermediate_size=37,
        max_position_embeddings=514,
        pad_token_id=tokenizer.pad_token_id,
        num_labels=1,
    )
    torch.manual_seed(0)
    reference = XLMRobertaForSequenceClassification(config).eval()
    reference.save_pretrained(tmp_path / "pt")
    tokenizer.save_pretrained(tmp_path / "pt")
    ORTModelForSequenceClassification.from_pretrained(tmp_path / "pt", export=True).save_pretrained(
        tmp_path / "onnx"
    )
    tokenizer.save_pretrained(tmp_path / "onnx")

    model = OptimumCrossEncoder(
        engine_args=EngineArgs(model_name_or_path=str(tmp_path / "onnx"), device="cpu")
    )
    query_docs = [("where is paris?", "paris " * 600), ("where is paris?", "in france")]
    scores = model.encode_post(model.encode_core(model.encode_pre(query_docs)))

    features = tokenizer(
        [list(qd) for qd in query_docs],
        padding=True,
        truncation="longest_first",
        return_tensors="pt",
    )
    assert features["input_ids"].shape[1] == 512
    with torch.no_grad():
        expected = reference(**features).logits.flatten().numpy()
    np.testing.assert_allclose(scores, expected, atol=1e-4)
