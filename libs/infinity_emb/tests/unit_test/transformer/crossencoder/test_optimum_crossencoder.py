import numpy as np
import torch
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


def test_bert_crossencoder_token_type_ids_vs_sentence_transformers():
    # BERT cross-encoders mark the document with token_type_ids=1. Without them the
    # ONNX model scores every pair as if query and document were one segment.
    model_name = "cross-encoder/ms-marco-MiniLM-L6-v2"
    model = OptimumCrossEncoder(
        engine_args=EngineArgs(
            model_name_or_path=model_name,
            device="cpu",
            onnx_do_not_prefer_quantized=True,
        )
    )
    model_unpatched = CrossEncoder(model_name)

    query = "How many people live in Berlin?"
    documents = [
        "Berlin has a population of 3,520,031 registered inhabitants in an area of 891.82 square kilometers.",
        "New York City is famous for the Metropolitan Museum of Art.",
        "Berlin is well known for its museums.",
    ]
    query_docs = [(query, doc) for doc in documents]

    encode_pre = model.encode_pre(query_docs)
    rankings = model.encode_post(model.encode_core(encode_pre))

    rankings_unpatched = model_unpatched.predict(query_docs, activation_fn=torch.nn.Identity())

    np.testing.assert_allclose(rankings, rankings_unpatched, rtol=1e-3, atol=1e-3)
