"""Qwen3-VL-4B as text encoder """

import math
from contextlib import contextmanager
from functools import partial

import torch
import torch.nn.functional as F
from torch import Tensor
from transformers import AutoProcessor, Qwen3VLForConditionalGeneration, initialization
from transformers.masking_utils import create_causal_mask

OUTPUT_LAYERS = (4, 8, 12, 16, 20, 24, 28, 32)
MAX_LENGTH = 4096
PAD_MULTIPLE = 80


@contextmanager
def no_random_draw():
    """Turns off the random draw of the weight initialization in transformers, for a model whose checkpoint is whole.

    transformers 5.8.1 ends ``from_pretrained`` with a pass that gives values to what the checkpoint lacks. For a
    bf16 weight of a linear or convolution layer it makes a float32 copy, draws random values into the copy and
    drops it. That takes about 16 s and changes nothing in the model. The rest of the pass stays on: it fills
    the rotary position tables, which no checkpoint holds.
    """
    draw = initialization.TORCH_INIT_FUNCTIONS["normal_"]
    initialization.TORCH_INIT_FUNCTIONS["normal_"] = lambda tensor, *args, **kwargs: tensor
    try:
        yield
    finally:
        initialization.TORCH_INIT_FUNCTIONS["normal_"] = draw


class TextEncoder:
    def __init__(self, path: str, device: str = "cuda"):
        with no_random_draw():
            model, loaded = Qwen3VLForConditionalGeneration.from_pretrained(path, torch_dtype=torch.bfloat16,
                                                                             output_loading_info=True)
        if loaded["missing_keys"]:  # with the draw off, such a weight would have no value
            raise RuntimeError(f"the text encoder checkpoint lacks {sorted(loaded['missing_keys'])[:5]}")
        self.model = model.to(device).eval()
        self.processor = AutoProcessor.from_pretrained(path)
        self.processor.tokenizer.padding_side = "right"
        self.device = device
        self.graphs = {}
        # only the outputs of layers 4..32 are read: the layers after the 32nd, the final norm and the lm_head
        # (logits of every position) are dropped, and the output of layer 32 is taken by a hook
        language = self.model.model.language_model
        self._last = None
        language.layers = language.layers[:OUTPUT_LAYERS[-1]]
        language.layers[-1].register_forward_hook(self._keep_last)
        self._cuda = None
        self.qkv, self.gate_up = [], []
        if str(device).startswith("cuda"):
            self._fuse()

    def _fuse(self) -> None:
        """Prepares the fused forward (see _fused): loads its kernels and makes one weight of q, k and v and one of
        gate and up per layer. The projections work as before: their weights become views of the merged ones."""
        language = self.model.model.language_model
        config, layers = language.config, language.layers
        try:
            linears = [m for m in layers.modules() if isinstance(m, torch.nn.Linear)]
            if not (config.hidden_size == 2560 and config.num_attention_heads == 32 and config.num_key_value_heads == 8
                    and layers[0].self_attn.head_dim == 128 and config.intermediate_size % 8 == 0
                    and config.hidden_act == "silu" and all(m.bias is None for m in linears)
                    and all(p.dtype == torch.bfloat16 for p in layers.parameters())):
                return
            from . import quant_cuda
            cuda = quant_cuda.get()
            for layer in layers:
                attn, mlp = layer.self_attn, layer.mlp
                for group, store in (((attn.q_proj, attn.k_proj, attn.v_proj), self.qkv),
                                     ((mlp.gate_proj, mlp.up_proj), self.gate_up)):
                    merged = torch.cat([m.weight.data for m in group])
                    start = 0
                    for m in group:
                        m.weight.data = merged[start:start + m.out_features]
                        start += m.out_features
                    store.append(merged)
                torch.cuda.empty_cache()  # gives the blocks of the separate weights back
            self._cuda = cuda
        except Exception as error:  # the transformers forward stays
            print(f"text encoder: no fused forward: {error!r}", flush=True)

    def _keep_last(self, module, args, output) -> None:
        self._last = output[0] if isinstance(output, tuple) else output

    @torch.inference_mode()
    def encode(self, prompt: str) -> tuple[Tensor, Tensor]:
        """prompt -> tokens (L, 20480) bf16 and ids (L, 4) = (0, 0, 0, position); L padded to a multiple of 80."""
        ids, mask, positions, length = self._tokenize(prompt)
        padded = bool((mask == 0).any())
        graph = self.graphs.get(length) if padded and self.device != "cpu" else None
        if graph is None and padded and self.device != "cpu" and length not in self.graphs:
            inputs = [t.to(self.device) for t in (ids, mask, positions)]
            tokens = self._forward(*inputs, length)
            self._capture(length, ids, mask, positions, self._choose(inputs, length, tokens))
            return tokens, self._ids(length)
        if graph is not None:
            static, out = graph[1], graph[2]
            static[0].copy_(ids)
            static[1].copy_(mask)
            static[2].copy_(positions)
            graph[0].replay()
            return out.clone(), self._ids(length)
        tokens = self._forward(ids.to(self.device), mask.to(self.device), positions.to(self.device), length)
        return tokens, self._ids(length)

    def _tokenize(self, prompt: str) -> tuple[Tensor, Tensor, Tensor, int]:
        """ids, mask and positions (1, L) of the prompt in its chat template, padded on the right to L, a multiple of
        80: what the tokenizer gives with padding="max_length" and max_length=L, from one call of it."""
        text = self.processor.apply_chat_template(
            [{"role": "user", "content": prompt}], tokenize=False, add_generation_prompt=True
        )
        tokenizer = self.processor.tokenizer
        ids = tokenizer(text, return_tensors="pt", truncation=True, max_length=MAX_LENGTH)["input_ids"]
        real = ids.shape[1]
        length = min(math.ceil(real / PAD_MULTIPLE) * PAD_MULTIPLE, MAX_LENGTH)
        ids = F.pad(ids, (0, length - real), value=tokenizer.pad_token_id)
        mask = torch.zeros_like(ids)
        mask[:, :real] = 1
        positions = (mask.long().cumsum(-1) - 1).masked_fill(mask == 0, 1)
        return ids, mask, positions, length

    def _ids(self, length: int) -> Tensor:
        """The ids of `length` text tokens: made once per length, the same tensor every call (see sampling.Plan)."""
        made = self.__dict__.setdefault("_made_ids", {})
        if length not in made:
            positions = torch.arange(length, device=self.device)
            made[length] = torch.stack([torch.zeros_like(positions)] * 3 + [positions], dim=-1)
        return made[length]

    def _forward(self, ids: Tensor, mask: Tensor, positions: Tensor, length: int) -> Tensor:
        output = self.model.model(
            input_ids=ids,
            attention_mask=mask,
            position_ids=positions[None].expand(4, -1, -1),
            output_hidden_states=True,
            use_cache=False,
        )
        hidden = output.hidden_states
        stacked = torch.stack([hidden[k] if k < OUTPUT_LAYERS[-1] else self._last for k in OUTPUT_LAYERS], dim=1)  # (1, 8, L, 2560)
        return stacked.permute(0, 2, 1, 3).reshape(length, -1).to(torch.bfloat16)

    def _fused(self, ids: Tensor, mask: Tensor, positions: Tensor, length: int, merged: bool = True) -> Tensor:
        """_forward for a padded input with the bits of the transformers forward and about 12 kernels per layer
        instead of 61. Per layer: the RMS norm with the residual sum before it as one kernel (twice), q, k and v
        as one GEMM (``merged``; gate and up too), the QK-norm with the rotation and the head layout of the attention
        call as one kernel, the same attention call, and the SiLU product as one kernel. The embedding, the mask and
        the rotary tables are those of transformers; the mask is turned once into the additive one that the
        attention call makes of a bool mask in every layer."""
        cuda, model = self._cuda, self.model.model
        language = model.language_model
        position_ids = positions[None].expand(4, -1, -1)
        x = model.get_input_embeddings()(ids)
        allowed = create_causal_mask(config=language.config, inputs_embeds=x, attention_mask=mask,
                                     past_key_values=None, position_ids=position_ids[0])
        if allowed is None or allowed.dtype != torch.bool:
            raise RuntimeError("no bool mask")
        bias = torch.where(allowed, 0.0, torch.full((), float("-inf"), dtype=x.dtype, device=x.device))
        cos, sin = (t.contiguous() for t in language.rotary_emb(x, position_ids[1:]))

        def new(*shape: int) -> Tensor:
            return torch.empty(shape, dtype=x.dtype, device=x.device)

        hidden = []
        h, delta = x, None  # the layer's input is h + delta
        for index, layer in enumerate(language.layers):
            attn, mlp = layer.self_attn, layer.mlp
            eps = layer.input_layernorm.variance_epsilon
            y = new(1, length, 2560)
            if delta is None:
                cuda.te_rms_norm(h, h, layer.input_layernorm.weight, h, y, length, 0, eps)
            else:
                total = new(1, length, 2560)
                cuda.te_rms_norm(h, delta, layer.input_layernorm.weight, total, y, length, 1, eps)
                h = total
            if index in OUTPUT_LAYERS:
                hidden.append(h)
            if merged:
                q, k, v = F.linear(y, self.qkv[index])[0].split((4096, 1024, 1024), dim=-1)
            else:
                q, k, v = attn.q_proj(y)[0], attn.k_proj(y)[0], attn.v_proj(y)[0]
            qo, ko, vo = new(1, 32, length, 128), new(1, 32, length, 128), new(1, 32, length, 128)
            cuda.te_qkv(q, k, v, q.stride(0), k.stride(0), v.stride(0), attn.q_norm.weight, attn.k_norm.weight,
                        cos, sin, qo, ko, vo, length, attn.q_norm.variance_epsilon)
            a = F.scaled_dot_product_attention(qo, ko, vo, attn_mask=bias, dropout_p=0.0, scale=attn.scaling,
                                               is_causal=False)
            delta = attn.o_proj(a.transpose(1, 2).contiguous().reshape(1, length, -1).contiguous())
            total, y = new(1, length, 2560), new(1, length, 2560)
            cuda.te_rms_norm(h, delta, layer.post_attention_layernorm.weight, total, y, length, 1,
                             layer.post_attention_layernorm.variance_epsilon)
            h = total
            width = mlp.gate_proj.out_features
            if merged:
                gate, up = F.linear(y, self.gate_up[index])[0].split(width, dim=-1)
            else:
                gate, up = mlp.gate_proj(y)[0], mlp.up_proj(y)[0]
            act = new(1, length, width)
            cuda.te_silu_mul(gate, up, act, gate.stride(0), up.stride(0), length, width)
            delta = mlp.down_proj(act)
        hidden.append(h + delta)
        stacked = torch.stack(hidden, dim=1)  # (1, 8, L, 2560)
        return stacked.permute(0, 2, 1, 3).reshape(length, -1).to(torch.bfloat16)

    def _choose(self, inputs: list[Tensor], length: int, tokens: Tensor):
        """The fastest forward that gives the bits of ``tokens``, the output of the transformers forward, on these
        inputs."""
        if self._cuda is not None:
            for merged in (True, False):
                try:
                    out = self._fused(*inputs, length, merged)
                    if out.shape == tokens.shape and torch.equal(out.view(torch.int16), tokens.view(torch.int16)):
                        return partial(self._fused, merged=merged)
                except Exception as error:
                    print(f"text encoder: fused forward failed at length {length}: {error!r}", flush=True)
        return self._forward

    @torch.inference_mode()
    def _capture(self, length: int, ids: Tensor, mask: Tensor, positions: Tensor, forward=None) -> None:
        """Records the forward of one padded length as a CUDA graph on static inputs."""
        try:
            static = [t.to(self.device).clone() for t in (ids, mask, positions)]
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                out = (forward or self._forward)(static[0], static[1], static[2], length)
            self.graphs[length] = (graph, static, out)
        except Exception as error:  # this length stays eager
            self.graphs[length] = None
            print(f"text encoder CUDA graph capture failed, running eagerly: {error!r}", flush=True)
