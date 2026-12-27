from pathlib import Path

import numpy as np
import pytest

import gguf
from gguf.scripts.gguf_add_draft_head import add_draft_head, check, choose_rows, convert

N_EMBD = 256
TOKENS = ["a", "b", "ab", "ba", "abb", "abc", "abcd", "<think>", "<|im_end|>", "[PAD9]"]
TYPES  = [1, 1, 1, 1, 1, 1, 1, 4, 3, 5]  # normal, user defined, control, unused


def write_model(path: Path, *, rotated: bool = True, extra: str | None = None, n_split: int = 0) -> None:
    rng = np.random.default_rng(1)
    writer = gguf.GGUFWriter(path, arch="qwen35")
    writer.add_block_count(3)
    writer.add_uint32("qwen35.nextn_predict_layers", 1)
    writer.add_float32("qwen35.rope.freq_base", 1e7)
    writer.add_token_list(TOKENS)
    writer.add_token_types(TYPES)
    if n_split:
        writer.add_uint16("split.count", n_split)
    if rotated:
        writer.add_prism_hadamard_weight_names(["output.weight", "blk.0.ffn_up.weight"])
    row = N_EMBD // 128 * 28
    for name in ["output.weight", "blk.0.ffn_up.weight"] + ([extra] if extra else []):
        writer.add_tensor(name, rng.integers(0, 256, (len(TOKENS), row), dtype=np.uint8), raw_dtype=gguf.GGMLQuantizationType.PTQ1_0)
    writer.add_tensor("output_norm.weight", rng.random(N_EMBD, dtype=np.float32))
    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()


def test_choose_rows():
    # always: the two single bytes, <think> and <|im_end|>; then the list without the unused token; then low ids
    assert choose_rows(TOKENS, TYPES, [9, 6, 0, 5], 5).tolist() == [0, 1, 6, 7, 8]
    assert choose_rows(TOKENS, TYPES, [9, 6, 0, 5], 7).tolist() == [0, 1, 2, 5, 6, 7, 8]
    assert choose_rows(TOKENS, TYPES, [], 9).tolist() == list(range(9))
    with pytest.raises(ValueError, match="at least 4 rows"):
        choose_rows(TOKENS, TYPES, [6], 3)
    with pytest.raises(ValueError, match="9 usable"):
        choose_rows(TOKENS, TYPES, [6], 10)
    with pytest.raises(ValueError, match="out of range"):
        choose_rows(TOKENS, TYPES, [10], 5)


@pytest.mark.parametrize("rotated", [True, False])
def test_add_draft_head(tmp_path, rotated):
    path_in, path_out = tmp_path / "in.gguf", tmp_path / "out.gguf"
    write_model(path_in, rotated=rotated)
    original = path_in.read_bytes()

    add_draft_head(path_in, path_out, [6, 3], 6)
    check(path_in, path_out)
    assert path_in.read_bytes() == original

    reader_in, reader_out = gguf.GGUFReader(path_in), gguf.GGUFReader(path_out)
    tensors_in  = {t.name: t for t in reader_in.tensors}
    tensors_out = {t.name: t for t in reader_out.tensors}
    assert list(tensors_out) == list(tensors_in) + ["blk.2.nextn.draft_head.weight", "blk.2.nextn.draft_head_ids.weight"]
    for name, tensor in tensors_in.items():
        assert tensors_out[name].data.tobytes() == tensor.data.tobytes()

    head, ids = tensors_out["blk.2.nextn.draft_head.weight"], tensors_out["blk.2.nextn.draft_head_ids.weight"]
    assert ids.tensor_type == gguf.GGMLQuantizationType.I32 and ids.data.tolist() == [0, 1, 3, 6, 7, 8]
    assert head.tensor_type == gguf.GGMLQuantizationType.PTQ1_0 and head.shape.tolist() == [N_EMBD, 6]
    for row, token in zip(head.data, ids.data):
        assert row.tobytes() == tensors_in["output.weight"].data[token].tobytes()

    # the server only rotates the input of the weights that are named here
    names = reader_out.get_field("prism.hadamard.weight_names")
    if rotated:
        assert names.contents() == ["output.weight", "blk.0.ffn_up.weight", "blk.2.nextn.draft_head.weight"]
    else:
        assert names is None


def test_check_finds_changed_bytes(tmp_path):
    path_in, path_out = tmp_path / "in.gguf", tmp_path / "out.gguf"
    write_model(path_in)
    add_draft_head(path_in, path_out, [6, 3], 6)
    data = bytearray(path_out.read_bytes())
    for name, error in (("output_norm.weight", "output_norm.weight differs"), ("blk.2.nextn.draft_head.weight", "does not hold the rows")):
        offset = next(t.data_offset for t in gguf.GGUFReader(path_out).tensors if t.name == name)
        data[offset] ^= 1
        (tmp_path / "bad.gguf").write_bytes(data)
        with pytest.raises(ValueError, match=error):
            check(path_in, tmp_path / "bad.gguf")
        data[offset] ^= 1


@pytest.mark.parametrize("extra", ["blk.2.nextn.draft_head.weight", "blk.2.nextn.shared_head_head.weight", "output.scale"])
def test_refuses_model_that_cannot_use_it(tmp_path, extra):
    write_model(tmp_path / "in.gguf", extra=extra)
    with pytest.raises(ValueError, match="cannot be added"):
        add_draft_head(tmp_path / "in.gguf", tmp_path / "out.gguf", [6], 6)
    assert not (tmp_path / "out.gguf").exists()


def add_metadata(path: Path, key: str, value: bytes) -> None:
    # as raw bytes, the writer refuses such values. The longer name keeps the tensor data aligned.
    key += "_" * (-(8 + len(key) + 4 + len(value)) % gguf.GGUF_DEFAULT_ALIGNMENT)
    data = path.read_bytes()
    n_kv = int.from_bytes(data[16:24], "little")
    kv = len(key).to_bytes(8, "little") + key.encode() + int(gguf.GGUFValueType.ARRAY).to_bytes(4, "little") + value
    path.write_bytes(data[:16] + (n_kv + 1).to_bytes(8, "little") + kv + data[24:])


ARRAY_EMPTY  = int(gguf.GGUFValueType.INT32).to_bytes(4, "little") + bytes(8)
ARRAY_NESTED = int(gguf.GGUFValueType.ARRAY).to_bytes(4, "little") + (1).to_bytes(8, "little") + \
    int(gguf.GGUFValueType.INT32).to_bytes(4, "little") + (2).to_bytes(8, "little") + bytes(8)


@pytest.mark.parametrize("value", [ARRAY_EMPTY, ARRAY_NESTED], ids=["empty", "nested"])
def test_refuses_metadata_that_cannot_be_kept(tmp_path, value):
    write_model(tmp_path / "in.gguf")
    add_metadata(tmp_path / "in.gguf", "some.array", value)
    with pytest.raises(ValueError, match="cannot be kept.*some.array"):
        convert(tmp_path / "in.gguf", tmp_path / "out.gguf", [6], 6)
    assert [p.name for p in tmp_path.iterdir()] == ["in.gguf"]


def test_refuses_split_model(tmp_path):
    write_model(tmp_path / "in.gguf", n_split=2)
    with pytest.raises(ValueError, match="2 parts of a split model"):
        convert(tmp_path / "in.gguf", tmp_path / "out.gguf", [6], 6)
    assert [p.name for p in tmp_path.iterdir()] == ["in.gguf"]


def test_new_file_gets_its_name_at_the_end(tmp_path, monkeypatch):
    path_in, path_out = tmp_path / "in.gguf", tmp_path / "out.gguf"
    write_model(path_in, n_split=1)

    def interrupted(*args):
        assert not path_out.exists()
        raise KeyboardInterrupt

    with monkeypatch.context() as m:
        m.setattr("gguf.scripts.gguf_add_draft_head.check", interrupted)
        with pytest.raises(KeyboardInterrupt):
            convert(path_in, path_out, [6], 6)
    assert [p.name for p in tmp_path.iterdir()] == ["in.gguf"]

    convert(path_in, path_out, [6], 6)
    check(path_in, path_out)
    assert sorted(p.name for p in tmp_path.iterdir()) == ["in.gguf", "out.gguf"]

    data = path_out.read_bytes()
    with pytest.raises(ValueError, match="exists already"):
        convert(path_in, path_out, [6], 6)
    assert path_out.read_bytes() == data
