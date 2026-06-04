import mlx.core as mx
from mlx_lm.models.qwen3 import ModelArgs, Qwen3Model
from .basics import linear, silu
from .attention import scaled_dot_product_attention_grouped
from .layer_norm import RMSNorm
from .positional_encoding import RoPE
from typing import Any
from .embedding import Embedding
from .quantize import dequantize_linear


class Qwen3MultiHeadAttention:
    def __init__(
        self,
        hidden_size: int,
        num_heads: int,
        num_kv_heads: int,
        head_dim: int,
        wq: mx.array,
        wk: mx.array,
        wv: mx.array,
        wo: mx.array,
        q_norm: mx.array,
        k_norm: mx.array,
        max_seq_len: int = 32768,
        theta: int = 1000000,
        rms_norm_eps: float = 1e-5,
    ):
        self.hidden_size = hidden_size
        self.num_heads = num_heads
        self.num_kv_heads = num_kv_heads
        self.head_dim = head_dim
        self.wq, self.wk, self.wv, self.wo = wq, wk, wv, wo
        self.q_norm = RMSNorm(head_dim, q_norm, rms_norm_eps)
        self.k_norm = RMSNorm(head_dim, k_norm, rms_norm_eps)
        self.rms_norm_eps = rms_norm_eps
        self.rope = RoPE(self.head_dim, max_seq_len, theta, False)

    def __call__(
        self,
        x: mx.array,
        mask: mx.array | str | None = None,
    ) -> mx.array:
        B, L, E = x.shape
        q = linear(x, self.wq)
        k = linear(x, self.wk)
        v = linear(x, self.wv)
        q = q.reshape(B, L, self.num_heads, self.head_dim)
        k = k.reshape(B, L, self.num_kv_heads, self.head_dim)
        v = v.reshape(B, L, self.num_kv_heads, self.head_dim)
        q = self.q_norm(q)
        k = self.k_norm(k)
        q = self.rope(q, offset=slice(0, L))
        k = self.rope(k, offset=slice(0, L))

        q = q.swapaxes(-2, -3)
        k = k.swapaxes(-2, -3)
        v = v.swapaxes(-2, -3)

        output = scaled_dot_product_attention_grouped(
            q.astype(mx.float32),
            k.astype(mx.float32),
            v.astype(mx.float32),
            mask=mask,
        ).astype(x.dtype)
        output = output.swapaxes(-2, -3)
        output = output.reshape(B, L, self.num_heads * self.head_dim)
        output = linear(output, self.wo)
        return output


class Qwen3MLP:
    def __init__(
        self,
        dim: int,
        hidden_dim: int,
        w_gate: mx.array,
        w_up: mx.array,
        w_down: mx.array,
    ):
        self.dim = dim
        self.hidden_dim = hidden_dim
        self.w_gate = w_gate
        self.w_up = w_up
        self.w_down = w_down

    def __call__(self, x: mx.array) -> mx.array:
        '''
        N.. is zero or more dimensions for batches
        E is hidden_size (embedding dimension of the model)
        I is intermediate_size (dimension of the hidden layer in MLP)
        L is the sequence length

        input: N.. x L x E
        w_gate: I x E
        w_up: I x E
        w_down: E x I
        output: N.. x L x E
        '''
        gated_x = x @ self.w_gate.T # N, L, I
        silu_gated_x = silu(gated_x) # N, L, I
        up_x = x @ self.w_up.T # N, L, I
        output = (silu_gated_x * up_x) @ self.w_down.T
        return output


class Qwen3TransformerBlock:
    def __init__(
        self,
        num_attention_heads: int,
        num_kv_heads: int,
        hidden_size: int,
        head_dim: int,
        intermediate_size: int,
        rms_norm_eps: float,
        wq: mx.array,
        wk: mx.array,
        wv: mx.array,
        wo: mx.array,
        q_norm: mx.array,
        k_norm: mx.array,
        w_gate: mx.array,
        w_up: mx.array,
        w_down: mx.array,
        w_input_layernorm: mx.array,
        w_post_attention_layernorm: mx.array,
        max_seq_len: int = 32768,
        theta: int = 1000000,
    ):
        self.mha = Qwen3MultiHeadAttention(
            hidden_size=hidden_size,
            num_heads=num_attention_heads,
            num_kv_heads=num_kv_heads,
            head_dim=head_dim,
            wq=wq,
            wk=wk,
            wv=wv,
            wo=wo,
            q_norm=q_norm,
            k_norm=k_norm,
            max_seq_len=max_seq_len,
            theta=theta,
            rms_norm_eps=rms_norm_eps,
        )
        self.input_norm = RMSNorm(dim=hidden_size, weight=w_input_layernorm, eps=rms_norm_eps)
        self.post_norm = RMSNorm(dim=hidden_size, weight=w_post_attention_layernorm, eps=rms_norm_eps)
        self.mlp = Qwen3MLP(
            dim=hidden_size,
            hidden_dim=intermediate_size,
            w_gate=w_gate,
            w_up=w_up,
            w_down=w_down,
        )

    def __call__(
        self,
        x: mx.array,
        mask: mx.array | str | None = None,
    ) -> mx.array:
        after_attn = self.mha(self.input_norm(x), mask=mask) + x
        after_mlp = self.mlp(self.post_norm(after_attn))
        return after_mlp + after_attn


class Qwen3ModelWeek1:
    def __init__(self, mlx_model: Any):
        model_args: ModelArgs = mlx_model.args
        model_weights: Qwen3Model = mlx_model.model

        self.layers = []

        for i in range(model_args.num_hidden_layers):
            layer_weigths = model_weights.layers[i]
            attn = layer_weigths.self_attn
            mlp = layer_weigths.mlp

            block = Qwen3TransformerBlock(
                num_attention_heads=model_args.num_attention_heads,
                num_kv_heads=model_args.num_key_value_heads,
                hidden_size=model_args.hidden_size,
                head_dim=model_args.head_dim,
                intermediate_size=model_args.intermediate_size,
                rms_norm_eps=model_args.rms_norm_eps,
                wq=dequantize_linear(attn.q_proj),
                wk=dequantize_linear(attn.k_proj),
                wv=dequantize_linear(attn.v_proj),
                wo=dequantize_linear(attn.o_proj),
                q_norm=attn.q_norm.weight,
                k_norm=attn.k_norm.weight,
                w_gate=dequantize_linear(mlp.gate_proj),
                w_up=dequantize_linear(mlp.up_proj),
                w_down=dequantize_linear(mlp.down_proj),
                w_input_layernorm=layer_weigths.input_layernorm.weight,
                w_post_attention_layernorm=layer_weigths.post_attention_layernorm.weight,
                max_seq_len=model_args.max_position_embeddings,
                theta=model_args.rope_theta,
            )

            self.layers.append(block)

        self.input_embedding = Embedding(
            vocab_size=model_args.vocab_size,
            embedding_dim=model_args.hidden_size,
            weight=dequantize_linear(model_weights.embed_tokens)
        )

        self.output_norm = RMSNorm(
            dim=model_args.hidden_size,
            weight=model_weights.norm.weight,
            eps=model_args.rms_norm_eps,
        )

        self.tie_word_embeddings = model_args.tie_word_embeddings
        if not self.tie_word_embeddings:
            self.w_lm_head = dequantize_linear(model_weights.lm_head)


    def __call__(
        self,
        inputs: mx.array,
    ) -> mx.array:
        h = self.input_embedding(inputs)
        L = inputs.shape[-1]

        for layer in self.layers:
            h = layer(h, mask="causal" if L > 1 else None)

        out = self.output_norm(h)

        if self.tie_word_embeddings:
            out = self.input_embedding.as_linear(out)
        else:
            out = linear(out, self.w_lm_head)

        return out
