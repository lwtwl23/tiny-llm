import mlx.core as mx
from mlx_lm.tokenizer_utils import TokenizerWrapper
from .qwen3_week1 import Qwen3ModelWeek1
from .qwen3_week2 import Qwen3ModelWeek2
from typing import Callable


def simple_generate(
    model: Qwen3ModelWeek1,
    tokenizer: TokenizerWrapper,
    prompt: str,
    sampler: Callable[[mx.array], mx.array] | None,
) -> str:
    def _step(model, y):
        '''
        y: N.. x S, where in week 1 we don't implement batch, so N.. = 1
        output_logits: N.. x S x vocab_size
        '''
        output_logits = model(y) # output_logits: N.. x S x vocab_size
        logits = output_logits[:, -1, :]
        if sampler is not None:
            return sampler(logits)
        return mx.argmax(logits, axis=-1)

    input_tokens = tokenizer.encode(prompt)
    all_tokens = [*input_tokens]
    detokenizer = tokenizer.detokenizer
    detokenizer.reset()
    while True:
        model_input = mx.array(all_tokens)
        model_input = mx.expand_dims(model_input, axis=0)
        output = _step(model, model_input)
        assert output.shape[0] == 1
        next_token = output[0].item()
        all_tokens.append(next_token)
        detokenizer.add_token(next_token)
        if next_token == tokenizer.eos_token_id:
            break
        print(detokenizer.last_segment, end="", flush=True)

    detokenizer.finalize()
    return detokenizer.text


def simple_generate_with_kv_cache(
    model: Qwen3ModelWeek2, tokenizer: TokenizerWrapper, prompt: str
) -> str:
    def _step(model, y, offset, kv_cache):
        pass


def speculative_generate(
    draft_model: Qwen3ModelWeek2,
    model: Qwen3ModelWeek2,
    draft_tokenizer: TokenizerWrapper,
    tokenizer: TokenizerWrapper,
    prompt: str,
) -> str:
    pass
