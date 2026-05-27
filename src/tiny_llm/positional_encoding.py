import mlx.core as mx


class RoPE:
    def __init__(
        self,
        dims: int,
        seq_len: int,
        base: int = 10000,
        traditional: bool = False,
    ):
        self.dims = dims
        self.seq_len = seq_len
        self.base = base
        self.traditional = traditional

        self.half_dims = self.dims // 2
        pair_index = mx.arange(self.half_dims, dtype=mx.float32)
        inv_freqs = mx.power(self.base, -2 * pair_index / self.dims)
        positions = mx.arange(self.seq_len, dtype=mx.float32)

        angles = positions.reshape(self.seq_len, 1) * inv_freqs.reshape(1, self.half_dims)

        self.cos_freqs = mx.cos(angles) # (seq_len, half_dims)
        self.sin_freqs = mx.sin(angles) # (seq_len, half_dims)

    def __call__(
        self, x: mx.array, offset: list[slice] | slice | None = None
    ) -> mx.array:
        # x: (N, L, H, D)
        N, L, H, D = x.shape
        assert D == self.dims

        if offset is None:
            cos = self.cos_freqs[:L, :] # (L, half_dims)
            sin = self.sin_freqs[:L, :] # (L, half_dims)
        else:
            cos = self.cos_freqs[offset, :]
            sin = self.sin_freqs[offset, :]

        cos = cos.reshape(1, L, 1, self.half_dims)
        sin = sin.reshape(1, L, 1, self.half_dims)

        if self.traditional:
            # reshaping x to (N, L, H, half_dims, 2)       
            x_pair= x.reshape(N, L, H, self.half_dims, 2)
            x_0 = x_pair[..., 0] # (N, L, H, half_dims)
            x_1 = x_pair[..., 1] # (N, L, H, half_dims)
        else:
            x_0 = x[..., :self.half_dims]
            x_1 = x[..., self.half_dims:]

        output_0 = x_0 * cos - x_1 * sin
        output_1 = x_0 * sin + x_1 * cos

        if self.traditional:
            output_pair = mx.stack([output_0, output_1], axis=-1)
            output = output_pair.reshape(N, L, H, D)
        else:
            output = mx.concat([output_0, output_1], axis=-1)
        
        return output


