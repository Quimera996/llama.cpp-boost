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

For one token the q, gate, k, v, relative-position and sink projections of a layer are one matmul with up to three columns. The Q8_0 weights are moved together after loading, inside the memory they already have. Only on CUDA and Metal. If the types are mixed, each run of two or more neighbouring Q8_0 projections is one matmul.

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

## Small batches in a long chat

The dense attention kernel for 2 to 8 tokens reads F16 only and makes an F16 copy of the whole K/V cache of another type. Such a batch, for example the end of every prompt, now takes the banded kernel when the copy would be larger than 32 MiB. The banded kernel reads the cache in place. Its bias product is computed in exact FP32.

| Variable | Default | Effect |
|---|---|---|
| `LLAMA_INKLING_DENSE_COPY_MAX_MIB` | 32 | the largest F16 copy in MiB, 0: never dense with a copy. Read at each graph build |
| `LLAMA_INKLING_DENSE_KV_MAX` | not set | the largest chat in cells for which a small batch stays dense. If it is set, the limit in MiB is not used, and a long chat can run out of device memory |
| `LLAMA_INKLING_DENSE_NMAX` | 8 | the largest batch that may take the dense kernel |
| `LLAMA_INKLING_BANDED_BIAS_TF32=N` | 0 | batches of N tokens or more have the bias product with the TF32 precision of cuBLAS, 1: all batches |

## Banded attention for q4_0 in long chats

From 32,768 cells of chat on, a decode step over a q4_0/q4_0 cache takes the banded kernel, which reads each K/V row once and not once per query head. This needs a context with one sequence: **start the server with `-np 1`**. With more slots the answers are as good, but long chats stay slower, and the server logs a warning.

| Variable | Default | Effect |
|---|---|---|
| `LLAMA_INKLING_BANDED_Q4_MIN_KV` | 32768 | the chat size in cells from which the banded kernel is used, 0: always, negative: never. Read at each graph build |

## Grid of the banded decode kernel

From 8,192 cells on, the number of blocks follows from the card: four times as many as fit on its SMs at a time (12 per SM on an RTX 4070).

| Variable | Default | Effect |
|---|---|---|
| `GGML_CUDA_BANDED_VEC_BLOCKS_PER_SM` | 2 below 8,192 cells, then automatic | a fixed number of blocks per SM, 1 to 64 |
| `GGML_CUDA_BANDED_VEC_WAVES` | 4 | how many times the SMs are filled in the automatic grid, 1 to 64 |

## Sampling from the full distribution with MSVC

With top-k 0 and top-p 1.0 the sampler works through the whole vocabulary for every token. With MSVC on x86-64 the maximum, the division and the filling of the candidate list use vector instructions. Every probability has the same bits. Other compilers get the same code with `-DCMAKE_CXX_FLAGS=-DLLAMA_SAMPLER_FORCE_VEC`.

| Variable | Effect |
|---|---|
| `LLAMA_SAMPLER_DISABLE_VEC_DIST` | with any value, even 0: the scalar loops |

## Attention from the query position alone

In a chat without gaps, cell p of the cache holds position p. Then the banded decode kernel works out the mask and the distances from the position of the token, and the server uploads neither. The cells are counted as they change. After a gap, or with a second sequence, the full inputs are used again.

| Variable | Effect |
|---|---|
| `LLAMA_KV_QPOS_DISABLE=1` | the mask and the distance table for every token |
| `LLAMA_KV_QPOS_CHECK=1` | for tests: compares both ways for every batch and aborts on a difference, slow |

## Expert matmuls for one token

An expert has short rows, so many threads of the general kernel have nothing to do. On compute capability 8.9 one warp now computes four rows of an expert. The signs of IQ2 weights are decoded with fewer instructions. The results have the same bits. One scale for each expert (`.scale` weights) is applied in the same kernel.

The layout covers IQ2_XXS, IQ2_XS, IQ2_S and Q2_0 with rows of up to 3,072 values and a multiple of 16 rows.

| Variable | Effect |
|---|---|
| `GGML_CUDA_DISABLE_MOE_VEC_SMALL_K` | with any value, even 0: the general kernel. The sign decode stays |
| `GGML_CUDA_DISABLE_MOE_SCALE_FOLD=1` | the scale in a kernel of its own |

## Q, K and V of a token in one kernel

With a q4_0 cache the CUDA backend normalizes, clips and rotates Q, K and V of one token and stores K and V in one kernel. The cache gets the same bytes on compute capability 8.9.

| Variable | Effect |
|---|---|
| `GGML_CUDA_DISABLE_KV_STORE_FUSION=1` | separate kernels |

## A thinking budget for the whole reply

`--reasoning-budget-per-reply` (request field `reasoning_budget_per_reply`) shares the budget of `--reasoning-budget` between all thinking blocks of a reply. It is off by default. See `tools/server/README.md`.

## A saved slot restored at load

`--slot-restore FILE` loads a saved slot into slot 0 each time the model is loaded. It needs `--slot-save-path`, the folder of the file, and is off by default. See `tools/server/README.md`.

## Depth mixes

For one token the messages of all looped layers are one mix per pass, and on CUDA the other depth mixes share one stack of block outputs and run in one kernel each.

| Variable | Effect |
|---|---|
| `LLAMA_MERGED_LOOP_MSG_DISABLE=1` | messages for every layer visit |
| `LLAMA_DEPTH_MIX_REUSE_DISABLE=1` | the mixes of one token as those of a larger batch. Read at each graph build |
| `GGML_CUDA_DISABLE_INKLING2_MIX_FUSION=1` | separate kernels, but the same graph |

## When the card has no memory left for CUDA graphs

A CUDA graph that does not fit in device memory no longer ends the program. The backend logs a warning, frees all captured graphs, runs the kernels without a graph (slower, the same results) and captures again after a pause.

| Variable | Default | Effect |
|---|---|---|
| `GGML_CUDA_GRAPH_RETRY_MS` | 60000 | the pause in milliseconds |
| `GGML_CUDA_GRAPH_TEST_OOM=N` | 0 | for tests: every Nth step that can need memory for a CUDA graph fails. Use it with `GGML_CUDA_GRAPH_RETRY_MS=0` |
