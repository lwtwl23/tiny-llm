import mlx.core as mx
from .quantize import QuantizedWeights


class Embedding:
    def __init__(self, vocab_size: int, embedding_dim: int, weight: mx.array):
        self.vocab_size = vocab_size
        self.embedding_dim = embedding_dim
        self.weight = weight

    def __call__(self, x: mx.array) -> mx.array:
        '''
        Embedding::__call__
        weight: vocab_size x embedding_dim
        Input: N.. (tokens)
        Output: N.. x embedding_dim (vectors)
        '''
        return self.weight[x]

    def as_linear(self, x: mx.array) -> mx.array:
        '''
        Embedding::as_linear
        weight: vocab_size x embedding_dim
        Input: N.. x embedding_dim
        Output: N.. x vocab_size
        '''
        return x @ self.weight.T

class QuantizedEmbedding:
    def __init__(self, vocab_size: int, embedding_dim: int, weight: QuantizedWeights):
        pass

    def __call__(self, x: mx.array) -> mx.array:
        pass

    def as_linear(self, x: mx.array) -> mx.array:
        pass
