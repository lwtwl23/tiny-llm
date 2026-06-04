import mlx.core as mx
import copy


def make_sampler(temp: float, top_p: float, top_k: int | None):
    def sample(logprobs: mx.array):
        if temp == 0:
            return mx.argmax(logprobs, axis=-1)

        if top_k is not None and top_k > 0:
            mask_num = logprobs.shape[0] - top_k
            indices = mx.argpartition(logprobs, kth=mask_num)
            logprobs[indices[:mask_num]] = -mx.inf

        if top_p is not None and top_p > 0:
            probs = mx.exp(logprobs)
            sorted_indices = mx.argsort(-probs)
            sorted_probs = mx.take_along_axis(probs, sorted_indices, axis=-1)
            sorted_logprobs = mx.take_along_axis(logprobs, sorted_indices, axis=-1)
            cum_probs = mx.cumsum(sorted_probs, axis=-1)
            
            mask = cum_probs <= top_p
            # 确保概率最大的lopprob元素是被保留的, 比如下面这个 case
            # sorted probs = [0.95, 0.03, 0.02]
            # top_p = 0.9
            # cumsum = [0.95, 0.98, 1.00]
            mask[:, 0] = True 

            logprobs[:, sorted_indices] = mx.where(
                mask,
                sorted_logprobs,
                -mx.inf
            )

        scaled_logprobs = logprobs / temp
        return mx.random.categorical(scaled_logprobs, axis=-1)

    return sample
