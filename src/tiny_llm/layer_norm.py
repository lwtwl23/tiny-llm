import mlx.core as mx
from numpy import square


class RMSNorm:
    def __init__(self, dim: int, weight: mx.array, eps: float = 1e-5):
        self.dim = dim
        self.weight = weight
        self.eps = eps

    def __call__(self, x: mx.array) -> mx.array:
        '''
        D is the embedding dimension.

        x: N.. x D
        weight: D
        output: N.. x D
        '''
        x32 = x.astype(mx.float32)
        mean_square = mx.sum(x32 * x32, axis=-1, keepdims=True) / x.shape[-1]
        o32 = x32 * mx.rsqrt(mean_square + self.eps) * self.weight
        return o32.astype(x.dtype)

