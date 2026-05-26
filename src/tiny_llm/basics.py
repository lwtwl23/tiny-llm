import mlx.core as mx
import math


def softmax(x: mx.array, axis: int) -> mx.array:
    # TODO: manual implementation
    return mx.softmax(x, axis=axis)


def linear(
    x: mx.array, # N x I
    w: mx.array, # O x I
    bias: mx.array | None = None, # O
) -> mx.array: # N x O
    return x @ w.T + bias


def silu(x: mx.array) -> mx.array:
    pass
