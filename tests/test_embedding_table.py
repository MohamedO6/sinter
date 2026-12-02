"""The embeddings of a language model read in place from its weight file, in float32 or bfloat16."""

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("safetensors")
from safetensors.torch import save_file  # noqa: E402

from targets.shared.llm import embedding_table  # noqa: E402


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_the_rows_of_the_table_are_the_embeddings_in_float32(tmp_path, dtype):
    table = torch.randn(50, 8).to(dtype)
    save_file({"other": torch.ones(3), "embed": table}, tmp_path / "model.safetensors")
    rows = embedding_table(tmp_path, "embed")[[4, 0, 49]]
    assert rows.dtype.name == "float32"
    assert torch.equal(torch.from_numpy(rows), table[[4, 0, 49]].float())
