import mlx.core as mx
from .basics import softmax, linear
import math


def scaled_dot_product_attention_simple(
    query: mx.array,
    key: mx.array,
    value: mx.array,
    scale: float | None = None,
    mask: mx.array | None = None,
) -> mx.array:
    prod = query @ mx.swapaxes(key, -1, -2)
    dim = query.shape[-1]
    if scale is not None:
        prod = prod * scale
    else:
        prod = prod / math.sqrt(dim)
    if mask is not None:
        prod = prod + mask
    return mx.softmax(prod, axis=-1) @ value


class SimpleMultiHeadAttention:
    def __init__(
        self,
        hidden_size: int,
        num_heads: int,
        wq: mx.array,
        wk: mx.array,
        wv: mx.array,
        wo: mx.array,
    ):
        self.hidden_size = hidden_size
        self.num_heads = num_heads
        self.wq = wq
        self.wk = wk
        self.wv = wv
        self.wo = wo

    def __call__(
        self,
        query: mx.array, # N x L x E
        key: mx.array, # N x L x E
        value: mx.array, # N x L x E
        mask: mx.array | None = None,
    ) -> mx.array:
        # wq/wk/wv: (H x D) x E
        q = query @ self.wq.T
        k = key @ self.wk.T
        v = value @ self.wv.T

        # N.. x L x H x D
        q = q.reshape(*q.shape[:-1], self.num_heads, -1)
        k = k.reshape(*k.shape[:-1], self.num_heads, -1)
        v = v.reshape(*v.shape[:-1], self.num_heads, -1)

        # N.. x H x L x D
        q = q.swapaxes(-3, -2)
        k = k.swapaxes(-3, -2)
        v = v.swapaxes(-3, -2)

        # N.. x H x L x D
        result = scaled_dot_product_attention_simple(
            query=q,
            key=k,
            value=v,
            mask=mask,
        )

        # N.. x L x H x D
        result = result.swapaxes(-3, -2)
        # N.. x L x E
        result = result.reshape(*result.shape[:-2], self.hidden_size)
        # wo: E x (H x D)
        output = result @ self.wo.T
        return output


def causal_mask(L: int, S: int, dtype: mx.Dtype) -> mx.array:
    row_idx = mx.arange(L).reshape(L, 1) # (L, 1)
    col_idx = mx.arange(S).reshape(1, S) # (1, S)
    allowed = col_idx <= row_idx + (S - L)
    return mx.where(
        allowed,
        mx.array(0, dtype=dtype),
        mx.array(-mx.inf, dtype=dtype)
    )


def scaled_dot_product_attention_grouped(
    query: mx.array,
    key: mx.array,
    value: mx.array,
    scale: float | None = None,
    mask: mx.array | str | None = None,
) -> mx.array:
    """
    N.. is zero or more dimensions for batches
    H_q is the number of query heads
    H is the number of key/value heads (H_q must be divisible by H)
    L is the query sequence length
    S is the key/value sequence length
    D is the head dimension

    query: N.. x H_q x L x D
    key: N.. x H x S x D
    value: N.. x H x S x D
    mask: N.. x H_q x L x S
    output: N.. x H_q x L x D
    """
    H_q, L, D = query.shape[-3], query.shape[-2], query.shape[-1]
    H, S = key.shape[-3], key.shape[-2]
    assert H_q % H == 0, f"cannot divide H_q({H_q}) by H({H})"
    n_repeats = H_q // H

    query = query.reshape(*query.shape[:-3], H, n_repeats, L, D)
    key = key.reshape(*key.shape[:-3], H, 1, S, D)
    value = value.reshape(*value.shape[:-3], H, 1, S, D)
    if mask == 'causal':
        mask = causal_mask(L, S, query.dtype)
    elif mask is not None:
        mask = mask.reshape(*mask.shape[:-3], H, n_repeats, L, S)

    simple_output= scaled_dot_product_attention_simple(
        query=query,
        key=key,
        value=value,
        scale=scale,
        mask=mask
    )
    
    # print(f"simple_output shape: {simple_output.shape}, H:{H}, H_q:{H_q}, L:{L}, D:{D}, S:{S}")
    output = simple_output.reshape(*simple_output.shape[:-4], H_q, L, D)
    return output
    


def flash_attention(
    query: mx.array,
    key: mx.array,
    value: mx.array,
    scale: float | None = None,
    mask: mx.array | None = None,
) -> mx.array:
    pass
