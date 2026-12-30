"""CPU test executor for the Neuron plugin: exercises placement, executor selection and the decide contract without
a Neuron device or a model. Registered as ``"echo"``; select it with ``--python-config '{"model": "echo"}'``.

``decide`` returns, for row i, values ``0 .. output_counts[i]-1`` (as float32) followed by padding and an action
probability of 1.0 in the last column, which is the shape every decision executor must return.
"""
from __future__ import annotations

from typing import Any

import numpy as np


class EchoExecutor:
    def __init__(self, **kwargs: Any) -> None:
        self.model_type = kwargs.get("model_type", "")
        self.placement = kwargs.get("placement")
        self.closed = False

    def submit(self, route: str, response: Any, payload: dict) -> None:
        try:
            if route != "decide":
                raise ValueError("the echo executor serves route 'decide' only; got %r" % route)
            counts = np.asarray(payload["output_counts"], dtype=np.int64)
            width = int(counts.max(initial=0)) + 1
            out = np.zeros((counts.shape[0], width), dtype=np.float32)
            for i, k in enumerate(counts):
                out[i, :k] = np.arange(k, dtype=np.float32)
            out[:, width - 1] = 1.0
        except BaseException as error:  # noqa: BLE001 - delivered to the router
            response.set_exception(error)
        else:
            response.set_result(out)

    def healthy(self) -> bool:
        return not self.closed

    def close(self) -> None:
        self.closed = True
