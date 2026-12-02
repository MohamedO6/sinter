"""The fake language model: a target whose cases are a batch with token counts and whose output is float scores."""

import numpy as np

from harness.adapter import load_target, practice_cases, starting_code


def test_the_output_is_float_scores_and_the_chain_of_its_layers():
    target = load_target("fake_llm")
    target.load(starting_code("fake_llm"))
    for case in practice_cases("fake_llm"):
        made = target.generate(case)
        assert made.dtype == np.float32 and made.shape == (case.params["batch"], case.params["new_tokens"], 64)
        state = target.start(case)
        for index in range(target.steps(case)):
            state = target.step(case, state, index)
        assert np.array_equal(target.decode(case, state), made)
        assert target.difference(made, made) == {"mean": 0.0, "worst": 0.0}
        assert target.difference(made[:, :1], made)["worst"] == np.inf
