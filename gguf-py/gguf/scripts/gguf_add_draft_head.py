#!/usr/bin/env python3
"""Copy a Qwen3.5 GGUF with an MTP block and add a small output matrix for the MTP drafts.

The draft reads the full output matrix only to find its most likely tokens. The new tensors hold the rows
of the most used tokens, copied bit for bit:

  blk.N.nextn.draft_head.weight      rows of output.weight, same type and same rotated basis
  blk.N.nextn.draft_head_ids.weight  I32, the token id of each row

The target model still checks every draft with the full matrix. Everything else in the file stays the same.
The new file gets its name only after it was checked against the original. Split models have to be merged first.
"""
from __future__ import annotations

import logging
import argparse
import hashlib
import os
import sys
from pathlib import Path

import numpy as np

# Necessary to load the local gguf package
if "NO_LOCAL_GGUF" not in os.environ and (Path(__file__).parent.parent.parent.parent / 'gguf-py').exists():
    sys.path.insert(0, str(Path(__file__).parent.parent.parent))

import gguf
from gguf.scripts.gguf_new_metadata import MetadataDetails, NewTensor, copy_with_new_metadata, get_field_data

logger = logging.getLogger("gguf-add-draft-head")


def always_included(tokens: list[str], token_types: list[int]) -> list[int]:
    # special tokens, tool call and thinking tags, and the single bytes (one character each in a BPE vocabulary)
    special = (gguf.TokenType.CONTROL, gguf.TokenType.USER_DEFINED, gguf.TokenType.BYTE)
    return [i for i, (token, token_type) in enumerate(zip(tokens, token_types)) if token_type in special or len(token) == 1]


def choose_rows(tokens: list[str], token_types: list[int], most_used: list[int], n_rows: int) -> np.ndarray:
    usable = [i for i, token_type in enumerate(token_types) if token_type != gguf.TokenType.UNUSED]
    if n_rows > len(usable):
        raise ValueError(f"{n_rows} rows asked for, the vocabulary has {len(usable)} usable tokens")
    if any(i < 0 or i >= len(tokens) for i in most_used):
        raise ValueError("the token list does not belong to this model: token id out of range")

    always = always_included(tokens, token_types)
    if n_rows < len(always):
        raise ValueError(f"at least {len(always)} rows are needed for the special tokens and the single bytes")

    # a short list is filled up in id order: BPE ids follow the merge order, so low ids are common tokens
    is_usable = set(usable)
    order = dict.fromkeys(always + [i for i in most_used if i in is_usable] + usable)
    return np.array(sorted(list(order)[:n_rows]), dtype=np.int32)


def check_metadata_types(reader: gguf.GGUFReader) -> None:
    # the gguf package reads nested arrays as flat ones and cannot write empty arrays
    array = gguf.GGUFValueType.ARRAY
    lost = [name for name, field in reader.fields.items() if field.types[:1] == [array] and (len(field.types) != 2 or field.types[1] == array)]
    if lost:
        raise ValueError(f"the type of this metadata cannot be kept (empty or nested array), remove it with gguf_new_metadata.py --remove-metadata: {', '.join(lost)}")


def add_draft_head(path_in: Path, path_out: Path, most_used: list[int], n_rows: int) -> None:
    reader = gguf.GGUFReader(path_in, 'r')
    n_split = get_field_data(reader, gguf.Keys.Split.LLM_KV_SPLIT_COUNT) or 0
    if n_split > 1:
        raise ValueError(f"the file is one of {n_split} parts of a split model, merge them first: llama-gguf-split --merge")
    check_metadata_types(reader)
    tensors = {tensor.name: tensor for tensor in reader.tensors}

    arch = get_field_data(reader, gguf.Keys.General.ARCHITECTURE)
    if arch != "qwen35" or get_field_data(reader, f"{arch}.nextn_predict_layers") != 1:
        raise ValueError("only qwen35 models with one MTP block can use a draft head")
    if "output.weight" not in tensors:
        raise ValueError("the model has no output.weight")

    prefix = f"blk.{get_field_data(reader, f'{arch}.block_count') - 1}.nextn"
    for name in (f"{prefix}.draft_head.weight", f"{prefix}.shared_head_head.weight", "output.scale"):
        if name in tensors:
            raise ValueError(f"the model has {name}, a draft head cannot be added")

    tokens = get_field_data(reader, gguf.Keys.Tokenizer.LIST)
    ids = choose_rows(tokens, get_field_data(reader, gguf.Keys.Tokenizer.TOKEN_TYPE), most_used, n_rows)

    output = tensors["output.weight"]
    new_tensors = [
        NewTensor(f"{prefix}.draft_head.weight",     output.data[ids], output.tensor_type),
        NewTensor(f"{prefix}.draft_head_ids.weight", ids,              gguf.GGMLQuantizationType.I32),
    ]

    # the rows are in the rotated basis of the output matrix, so the server has to rotate their input too
    new_metadata = {}
    key = gguf.Keys.PrismHadamard.WEIGHT_NAMES
    rotated = get_field_data(reader, key) or []
    if "output.weight" in rotated:
        new_metadata[key] = MetadataDetails(gguf.GGUFValueType.ARRAY, rotated + [new_tensors[0].name], sub_type=gguf.GGUFValueType.STRING)

    writer = gguf.GGUFWriter(path_out, arch=arch, endianess=reader.endianess)
    alignment = get_field_data(reader, gguf.Keys.General.ALIGNMENT)
    if alignment is not None:
        writer.data_alignment = alignment
    copy_with_new_metadata(reader, writer, new_metadata, [], new_tensors)

    logger.info(f"* {new_tensors[0].name}: {n_rows} rows, {new_tensors[0].data.nbytes / 2**20:.1f} MiB")


def check(path_in: Path, path_out: Path) -> None:
    reader_in  = gguf.GGUFReader(path_in,  'r')
    reader_out = gguf.GGUFReader(path_out, 'r')

    def describe(tensor: gguf.ReaderTensor):
        return tensor.tensor_type, tensor.shape.tolist(), hashlib.sha256(tensor.data).hexdigest()

    tensors_out = {tensor.name: tensor for tensor in reader_out.tensors}
    for tensor in reader_in.tensors:
        if describe(tensor) != describe(tensors_out.pop(tensor.name)):
            raise ValueError(f"{tensor.name} differs from the original")

    changed = []
    for name, field in reader_in.fields.items():
        field_out = reader_out.get_field(name)
        if not name.startswith("GGUF.") and (field_out is None or field_out.types != field.types or field_out.contents() != field.contents()):
            changed.append(name)
    if not set(changed) <= {gguf.Keys.PrismHadamard.WEIGHT_NAMES}:
        raise ValueError(f"metadata differs from the original: {changed}")

    data = {name.split(".")[-2]: tensor.data for name, tensor in tensors_out.items()}
    output = next(tensor.data for tensor in reader_in.tensors if tensor.name == "output.weight")
    if set(data) != {"draft_head", "draft_head_ids"} or not np.array_equal(output[data["draft_head_ids"]], data["draft_head"]):
        raise ValueError("the draft head does not hold the rows of output.weight")

    logger.info(f"* Checked: {len(reader_in.tensors)} tensors have the same sha256 as in the original, the draft head rows are equal to those of output.weight")


def convert(path_in: Path, path_out: Path, most_used: list[int], n_rows: int) -> None:
    # an interrupted run must not leave a file that looks like a finished model
    path_tmp = path_out.with_name(path_out.name + ".tmp")
    for path in (path_out, path_tmp):
        if path.exists():
            raise ValueError(f"{path} exists already")
    try:
        add_draft_head(path_in, path_tmp, most_used, n_rows)
        check(path_in, path_tmp)
        path_tmp.rename(path_out)
    finally:
        path_tmp.unlink(missing_ok=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("input",        type=Path, help="GGUF format model input filename, only read")
    parser.add_argument("output",       type=Path, help="GGUF format model output filename, must not exist")
    parser.add_argument("--tokens",     type=Path, required=True, help="text file with one token id per line, most used first; more columns are ignored (see scripts/token-counts.py)")
    parser.add_argument("--rows",       type=int,  default=32768, help="number of tokens the draft can propose (default: %(default)s)")
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO)

    most_used = [int(line.split()[0]) for line in args.tokens.read_text().splitlines() if line.strip()]
    try:
        convert(args.input, args.output, most_used, args.rows)
    except ValueError as e:
        sys.exit(f"error: {e}")


if __name__ == '__main__':
    main()
