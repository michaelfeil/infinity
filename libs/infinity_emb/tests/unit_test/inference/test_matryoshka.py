import numpy as np
import pytest

from infinity_emb.inference.batch_handler import matryososka_slice
from infinity_emb.primitives import MatryoshkaDimError


@pytest.mark.parametrize("dtype", [np.float16, np.float32, np.float64])
@pytest.mark.parametrize("dimensions", [1, 2])
def test_truncated_dense_embeddings_are_normalized(dtype, dimensions):
    embeddings = [
        np.array([3, 4, 12], dtype=dtype) / 13,
        np.array([-5, 12, 84], dtype=dtype) / 85,
    ]
    originals = [e.copy() for e in embeddings]
    for e in embeddings:
        e.setflags(write=False)

    result = matryososka_slice(embeddings, dimensions)

    expected = [[1], [-1]] if dimensions == 1 else [[0.6, 0.8], [-5 / 13, 12 / 13]]
    np.testing.assert_allclose(result, expected, atol=1e-3)
    for actual, embedding, original in zip(result, embeddings, originals):
        assert actual.dtype == dtype
        np.testing.assert_array_equal(embedding, original)
        assert not np.shares_memory(actual, embedding)


def test_zero_prefix_stays_finite():
    embeddings = [np.array([0, 0, 1], dtype=np.float32), np.zeros(3, dtype=np.float32)]

    with np.errstate(divide="raise", invalid="raise"):
        result = matryososka_slice(embeddings, 2)

    np.testing.assert_array_equal(result, np.zeros((2, 2)))


@pytest.mark.parametrize("dimensions", [None, 0, 3])
def test_full_embeddings_preserve_values(dimensions):
    embeddings = [np.array([3, 4, 12], dtype=np.float32)]

    result = matryososka_slice(embeddings, dimensions)

    np.testing.assert_array_equal(result, embeddings)
    if not dimensions:
        assert result is embeddings


@pytest.mark.parametrize("dtype", [np.int8, np.uint8])
def test_quantized_embeddings_preserve_values(dtype):
    embeddings = [np.array([3, 4, 12], dtype=dtype)]

    result = matryososka_slice(embeddings, 2)

    np.testing.assert_array_equal(result[0], [3, 4])
    assert result[0].dtype == dtype


def test_multi_vector_embeddings_preserve_magnitude():
    embeddings = [np.array([[3, 4, 12], [5, 12, 84], [8, 15, 112]], dtype=np.float32)]

    result = matryososka_slice(embeddings, 2)

    assert result[0].ndim == 2
    assert np.all(np.linalg.norm(result[0], axis=-1) > 1)


@pytest.mark.parametrize("dimensions", [-1, 4])
def test_invalid_dimensions(dimensions):
    with pytest.raises(MatryoshkaDimError):
        matryososka_slice([np.ones(3, dtype=np.float32)], dimensions)
