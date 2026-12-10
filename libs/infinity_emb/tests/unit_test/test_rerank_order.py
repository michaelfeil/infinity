import asyncio
from types import SimpleNamespace
from unittest.mock import AsyncMock

import numpy as np
import pytest

from infinity_emb.inference.batch_handler import BatchHandler


@pytest.mark.parametrize(
    ("logits", "top_n", "expected_indices", "expected_scores"),
    [
        ([30.0, 60.0, 60.0, 0.0], None, [1, 2, 0, 3], [1.0, 1.0, 1.0, 0.5]),
        ([30.0, 60.0, 60.0, 0.0], 1, [1], [1.0]),
        ([-120.0, -110.0, -110.0, 0.0], 3, [3, 1, 2], [0.5, 0.0, 0.0]),
        ([-1.0, 1.0, 1.0, 0.0], None, [1, 2, 3, 0], [0.73105858, 0.73105858, 0.5, 0.26894142]),
    ],
)
def test_rerank_preserves_logit_order_when_normalized_scores_tie(
    logits, top_n, expected_indices, expected_scores, monkeypatch
):
    handler = BatchHandler([SimpleNamespace(capabilities={"rerank"})], max_batch_size=4)
    documents = ["first", "second", "third", "fourth"]
    monkeypatch.setattr(
        handler, "_schedule", AsyncMock(return_value=(list(np.array(logits, dtype=np.float32)), 12))
    )

    with np.errstate(over="raise"):
        results, usage = asyncio.run(handler.rerank(query="query", docs=documents, top_n=top_n))

    assert [result.index for result in results] == expected_indices
    assert [result.document for result in results] == [documents[i] for i in expected_indices]
    assert [result.relevance_score for result in results] == pytest.approx(expected_scores)
    assert usage == 12

    raw_results, _ = asyncio.run(
        handler.rerank(query="query", docs=documents, top_n=top_n, raw_scores=True)
    )
    assert [result.index for result in raw_results] == expected_indices
    assert [result.relevance_score for result in raw_results] == [
        logits[i] for i in expected_indices
    ]
