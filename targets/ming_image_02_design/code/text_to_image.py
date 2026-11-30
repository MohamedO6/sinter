"""Text to image with the defaults of ``infer.py``, for a caller that loads the model once and makes many images.

``generate`` is the chain of the single steps: ``decode`` of the state after ``steps`` calls of ``step``, starting
from ``start``. A state is the fp32 latents between two steps.
"""

from argparse import Namespace
from pathlib import Path

import infer
from inference_profile import load_checkpoint_capabilities

TASK = "text-to-image"


class TextToImage:
    def __init__(self, model_directory, dtype: str = "bfloat16", attn_implementation: str = "eager"):
        """Loads the model as ``infer.py`` does with its default options, on one GPU."""
        directory = Path(model_directory)
        options = Namespace(processor=None, dtype=dtype, attn_implementation=attn_implementation, device="cuda:0",
                            device_map="balanced", num_gpus=1)
        self.model, self.processor = infer.load_model_and_processor(directory, options)
        self.profile = load_checkpoint_capabilities(directory)
        self.sampling = self.profile.resolve_sampling_parameters()
        self.dtype = infer._dtype(dtype)

    @property
    def steps(self) -> int:
        return self.sampling.steps

    def run(self, prompt: str, width: int, height: int, seed: int, steps: int | None = None, **mode):
        sampling = self.sampling if steps is None else self.profile.resolve_sampling_parameters(steps=steps)
        return infer.run_generation(self.model, self.processor, self.profile, task=TASK, prompt=prompt,
                                    input_image=None, resolution=None, sampling=sampling, seed=seed, num_layers=1,
                                    dtype=self.dtype, width=width, height=height, **mode)

    def generate(self, prompt: str, width: int, height: int, seed: int, steps: int | None = None):
        """The image, a PIL image in RGBA, of the size asked for."""
        return self.run(prompt, width, height, seed, steps)[0]

    def start(self, prompt: str, width: int, height: int, seed: int):
        """The seeded noise: the state before the first step."""
        return self.run(prompt, width, height, seed, mode="start")

    def step(self, prompt: str, width: int, height: int, seed: int, state, index: int):
        """The state after step ``index`` (counted from 0), from ``state``, the state before that step."""
        return self.run(prompt, width, height, seed, mode="step", state=state, step_index=index)

    def decode(self, prompt: str, width: int, height: int, seed: int, state):
        """The image of the state after the last step, as ``generate`` returns it."""
        return self.run(prompt, width, height, seed, mode="decode", state=state)[0]
