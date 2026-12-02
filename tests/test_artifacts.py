import hashlib
import struct

import torch

from leworldmodel.experiments.artifacts import model_hash, sha256_file


def test_sha256_file_hashes_raw_bytes_across_chunk_boundary(tmp_path):
    path = tmp_path / "artifact.json"
    # The CR and LF fall on opposite sides of the 4 MiB read boundary.
    contents = b"x" * (4 * 1024 * 1024 - 1) + b"\r\n\x00\xff"
    path.write_bytes(contents)
    expected = hashlib.sha256(contents).hexdigest()

    assert sha256_file(path) == expected
    assert sha256_file(str(path)) == expected


def test_model_hash_includes_buffers_dtype_shape_and_raw_bytes():
    module = torch.nn.Module()
    module.register_parameter("weight", torch.nn.Parameter(torch.tensor([1.25, -2.0], dtype=torch.float32)))
    counts = torch.tensor([[1, 2], [3, 4]], dtype=torch.int16).T
    module.register_buffer("counts", counts)

    # The transposed buffer is serialized in logical row order.
    expected_bytes = (
        b"weight(torch.float32, (2,))"
        + struct.pack("=2f", 1.25, -2.0)
        + b"counts(torch.int16, (2, 2))"
        + struct.pack("=4h", 1, 3, 2, 4)
    )
    assert model_hash(module) == hashlib.sha256(expected_bytes).hexdigest()


def test_model_hash_uses_state_dict_insertion_order():
    first = torch.nn.Module()
    first.register_buffer("z", torch.tensor(5))
    first.register_buffer("a", torch.tensor(8))
    second = torch.nn.Module()
    for name in ("a", "z"):
        second.register_buffer(name, first.get_buffer(name))

    assert model_hash(first) != model_hash(second)
