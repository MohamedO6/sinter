"""Qwen3-VL-4B as text encoder """

import math
from contextlib import contextmanager

import torch
from torch import Tensor
from transformers import AutoProcessor, Qwen3VLForConditionalGeneration, initialization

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

    def _keep_last(self, module, args, output) -> None:
        self._last = output[0] if isinstance(output, tuple) else output

    @torch.inference_mode()
    def encode(self, prompt: str) -> tuple[Tensor, Tensor]:
        """prompt -> tokens (L, 20480) bf16 and ids (L, 4) = (0, 0, 0, position); L padded to a multiple of 80."""
        text = self.processor.apply_chat_template(
            [{"role": "user", "content": prompt}], tokenize=False, add_generation_prompt=True
        )
        tokenizer = self.processor.tokenizer
        real = tokenizer(text, return_tensors="pt", truncation=True, max_length=MAX_LENGTH)["input_ids"].shape[1]
        length = min(math.ceil(real / PAD_MULTIPLE) * PAD_MULTIPLE, MAX_LENGTH)
        inputs = tokenizer(text, return_tensors="pt", padding="max_length", truncation=True, max_length=length)
        mask = inputs["attention_mask"]
        padded = bool((mask == 0).any())
        positions = (mask.long().cumsum(-1) - 1).masked_fill(mask == 0, 1)
        ids = inputs["input_ids"]
        graph = self.graphs.get(length) if padded and self.device != "cpu" else None
        if graph is None and padded and self.device != "cpu" and length not in self.graphs:
            tokens = self._forward(ids.to(self.device), mask.to(self.device), positions.to(self.device), length)
            self._capture(length, ids, mask, positions)  # the eager call above has warmed every kernel up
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

    def _ids(self, length: int) -> Tensor:
        positions = torch.arange(length, device=self.device)
        return torch.stack([torch.zeros_like(positions)] * 3 + [positions], dim=-1)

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

    @torch.inference_mode()
    def _capture(self, length: int, ids: Tensor, mask: Tensor, positions: Tensor) -> None:
        """Records the forward of one padded length as a CUDA graph on static inputs."""
        try:
            static = [t.to(self.device).clone() for t in (ids, mask, positions)]
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                out = self._forward(static[0], static[1], static[2], length)
            self.graphs[length] = (graph, static, out)
        except Exception as error:  # this length stays eager
            self.graphs[length] = None
            print(f"text encoder CUDA graph capture failed, running eagerly: {error!r}", flush=True)
