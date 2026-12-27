# Inkling 2: faster decoding on RTX 40 cards

This page lists the changes of this branch and the environment variables that turn each of them off. Everything is on by default. Unless a table says something else, a variable is set to `1` to have the effect and is read when the server starts or the model is loaded.

The changes are aimed at one user with one long chat on a card of the RTX 40 series: `inkling2` models, one token at a time, a q4_0 K/V cache. Larger batches, LoRA adapters, other cache types and other backends keep the original paths where a change does not cover them.

A start command that uses all of them:

```
llama-server -m inkling-2-mini.gguf --jinja -np 1 -c 294912 -ngl 99 -fa on --cache-type-k q4_0 --cache-type-v q4_0 -ub 256 --fit off
```

At load time and with the first tokens the server logs which of the fast paths it uses.

## Merged loop controls

A looped layer has small control weights for q, k, v and the feed-forward part. For one token the three down projections are one matmul and all their forget and gain logits another one. The merged tensors lie over the loaded weights, no memory is added. The load log says how many controls were merged.

| Variable | Effect |
|---|---|
| `LLAMA_MERGED_CTRL_DISABLE=1` | separate matmuls |

## Fused loop controller

The CUDA backend runs the gate and the update of a loop controller in two kernels, for the forms that the graph has: one token with merged weights, and up to 8 tokens with separate ones.

| Variable | Effect |
|---|---|
| `GGML_CUDA_DISABLE_LOOP_CTRL_FUSION=1` | a kernel for each op |

## Stacked attention projections

For one token the q, gate, k, v, relative-position and sink projections of a layer are one matmul with up to three columns. The Q8_0 weights are moved together after loading, inside the memory they already have. Only on CUDA and Metal.

On NVIDIA cards with compute capability 10.0 and above (RTX 50) a single Q8_0 column is multiplied with F32 activations and three columns with activations rounded to 8 bits. There the stacked path is slightly less exact.

| Variable | Effect |
|---|---|
| `LLAMA_STACKED_ATTN_DISABLE=1` | a matmul for each projection |

## Relative-position bias in one kernel

The bias table of the dense attention (pad, matmul, subtract the sinks) is one kernel on CUDA.

| Variable | Effect |
|---|---|
| `GGML_CUDA_DISABLE_REL_BIAS_FUSION=1` | three ops, the matmul with the TF32 precision of cuBLAS |
| `LLAMA_INKLING_AS_CUDA=1` | for tests: every backend gets the graph that is built for CUDA. Read at each graph build |
