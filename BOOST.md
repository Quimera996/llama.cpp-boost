# Branch `bonsai`: Ternary Bonsai 2.5 27B on a 12 GB card

Prism's llama.cpp b12397 plus 10 commits. They make Bonsai with its MTP draft head write faster, above all in long chats, and shorten the wait after a tool call. The whole model is on the card. We measured only an RTX 4070 12 GB on Linux.

## Build

You need CMake, Ninja, a C++ compiler that your CUDA version supports, and CUDA.

```bash
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=89
cmake --build build -j 8 --target llama-server
```

- `89` is the RTX 40 series. For another card use `native`.
- CUDA is not found: add `-DCMAKE_CUDA_COMPILER=/opt/cuda/bin/nvcc` (Arch) or `/usr/local/cuda/bin/nvcc` (NVIDIA's installer).
- nvcc rejects your compiler: install an older GCC and add `-DCMAKE_CUDA_HOST_COMPILER=/usr/bin/g++-15`.
- 16 GB of RAM are enough for about 10 jobs (`-j 10`), use fewer if the build runs out of memory.

We built on CachyOS with CUDA 13.5.1 and GCC 16.2, with these flags for a Zen 4 processor instead of the default (`GGML_NATIVE`): `-DGGML_NATIVE=OFF -DGGML_SSE42=ON -DGGML_AVX=ON -DGGML_AVX2=ON -DGGML_FMA=ON -DGGML_F16C=ON -DGGML_BMI2=ON -DGGML_AVX512=ON -DGGML_AVX512_VBMI=ON -DGGML_AVX512_VNNI=ON -DGGML_AVX512_BF16=ON`. Not tested: Windows, other distributions, other processors, the build with `GGML_NATIVE`, other cards.

## Model

[prism-ml/Ternary-Bonsai-2.5-27B-GGUF](https://huggingface.co/prism-ml/Ternary-Bonsai-2.5-27B-GGUF), the file `Ternary-Bonsai-2.5-27B-PTQ1_0-mtp.gguf` (6.2 GB).

```bash
hf download prism-ml/Ternary-Bonsai-2.5-27B-GGUF Ternary-Bonsai-2.5-27B-PTQ1_0-mtp.gguf --local-dir models
```

## Start (12 GB card, 16 GB of RAM, 174k context)

```bash
build/bin/llama-server -m models/Ternary-Bonsai-2.5-27B-PTQ1_0-mtp.gguf --jinja -np 1 -c 174080 -ngl 99 -fa on --fit off \
  -ctk q4_0 -ctv q4_0 -t 6 --cache-ram 0 \
  --spec-type draft-mtp --spec-draft-n-min 0 --spec-draft-n-max 2 --spec-draft-p-min 0 --spec-draft-window 8192 \
  --temp 1.0 --top-p 0.95 --top-k 20 --min-p 0
```

- This locks no RAM, everything is on the card. About 1 GB of the card stayed free.
- **RAM:** without `--cache-ram 0` the server keeps earlier chats in up to 8 GB of RAM. That is useful if you switch between chats, but a lot on a PC with 16 GB: try `--cache-ram 2048`.
- 2 drafts were the best on our card, 1 and 3 were slower.
- `--spec-draft-window 8192` saves about 700 MiB on the card. It is an option of Prism's version, the original in our tables has it too.

## Small draft head (optional, 3 to 5 tokens per second)

The drafts only need the most used tokens. A script copies the model file and adds a small output matrix for them. The original file is only read, the copy needs another 6.2 GB.

```bash
pip install numpy tqdm pyyaml requests
# with the server from above running: count the tokens of code and documents like those you work with
python3 scripts/token-counts.py --url http://127.0.0.1:8080 --out tokens.txt my-project/ docs/
python3 gguf-py/gguf/scripts/gguf_add_draft_head.py models/Ternary-Bonsai-2.5-27B-PTQ1_0-mtp.gguf models/bonsai-dh32k.gguf --tokens tokens.txt --rows 32768
```

Then start the server with `-m models/bonsai-dh32k.gguf`. No other option is needed. Our list came from about 10 MB of public code and documentation. The list and the new file show which tokens your texts use: do not share them if the texts are private.

What to expect on our PC, with the small draft head: 142 tokens per second in a short chat, 126 at 35k tokens, 95 at 150k. The original wrote 133, 112 and 76.

## Switches

| Switch | What it does | Same bits |
|---|---|---|
| `GGML_CUDA_FA_NARROW_VERIFY=0` | turns off the smaller attention tile for checking 2 or 3 drafts. `1` uses it on all cards and for q8_0 too, which we did not measure | **no** |
| `GGML_CUDA_FA_PRELOAD_Q=0` | turns off loading the next part of the q4_0 chat memory ahead | yes |
| `GGML_CUDA_DISABLE_PTQ1_PT_96T=1` | turns off 96 instead of 128 threads per block in the PTQ1_0 kernel | yes |
| `-DCMAKE_CUDA_FLAGS=-DGGML_CUDA_FA_DEQUANT_F32` | **build flag**: converts the chat memory in full instead of half precision | yes |
| `LLAMA_MTP_DRAFT_HEAD_OFF` | set to any value, also `0`: ignores the small draft head | other drafts |
| `LLAMA_KV_SEQ_RM_RANGE_DISABLE=1` | removes rejected drafts with a pass over the whole chat again | yes |
| `LLAMA_SPEC_PROMPT_SKIP_DISABLE=1` | copies the tokens of the chat for every draft again | yes |
| `LLAMA_SPEC_SMPL_SKIP_DISABLE=1` | copies the sampler for every draft again | yes |
| `LLAMA_SERVER_CKPT_KEEP_DISABLE=1` | copies the state again after going back to a checkpoint | yes |
| `LLAMA_TOKENIZE_KNOWN_TEXTS_DISABLE=1` | tokenizes the whole chat for every request again | yes |
| `LLAMA_SPEC_REJECTION_EOG_DISABLE=1` | turns off a fix that matters only with `--spec-draft-sampling probabilistic` | the answer yes |

More in `docs/build.md` and `docs/speculative.md`.

## Measure it yourself

Save this as `speed.py`. It prints the timings of llama-server for four different replies.

```python
import json, sys, urllib.request
text = open(sys.argv[1]).read() if len(sys.argv) > 1 else ""   # a long text file for a long chat
for seed in range(4):
    body = {"prompt": text + "\n\nExplain what a database index is.\n", "n_predict": 300, "ignore_eos": True, "cache_prompt": False, "seed": seed}
    r = urllib.request.Request("http://127.0.0.1:8080/completion", json.dumps(body).encode(), {"Content-Type": "application/json"})
    t = json.load(urllib.request.urlopen(r))["timings"]
    print(f"read {t['prompt_n']} at {t['prompt_per_second']:.0f} tok/s, wrote {t['predicted_n']} at {t['predicted_per_second']:.1f} tok/s, drafts {t.get('draft_n_accepted')} of {t.get('draft_n')}")
```

Run it, stop the server, put switches in front of the start command (`GGML_CUDA_FA_PRELOAD_Q=0 build/bin/llama-server ...`) and run it again. The speed depends a lot on how many drafts are right, and that depends on the text: we saw 97 to 125 tokens per second for eight tasks with the same settings. Compare the same prompts and seeds, use several, and look at the share of accepted drafts too. For the difference to the original, build Prism's b12397 with the same flags.

## Do the answers stay the same?

Only one change alters the last digits: the smaller attention tile (`GGML_CUDA_FA_NARROW_VERIFY`), because it adds the same numbers in another order. We compared the next-token probabilities with the old kernel: KL divergence 0.0003 at 2k tokens and 0.0007 at 35k. Reading with `-ub 256` instead of 512 gives 0.0007 and 0.0005. So the texts can differ, but we found no sign that they get worse.

The small draft head only changes the drafts. The full model still checks each one, and in our test 9 of 9 texts were the same with it.
