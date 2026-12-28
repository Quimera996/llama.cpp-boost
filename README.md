# llama.cpp-boost

Faster [llama.cpp](https://github.com/ggml-org/llama.cpp) for big models on RTX 40 cards. Built and measured on an RTX 4070 (12 GB).

This is a fork with one branch per model. Each branch starts from the llama.cpp version that ran that model best in our tests and adds our changes as small commits. Almost every change that affects speed has a switch to turn it off; `BOOST.md` in each branch lists them and names the exceptions.

| Branch | Model | Starts from |
|---|---|---|
| `qwen4` | Qwen4 35B-A3B | [llama.cpp](https://github.com/ggml-org/llama.cpp) b13718 |
| `bonsai` | Ternary Bonsai 2.5 27B | [Prism's llama.cpp](https://github.com/PrismML-Eng/llama.cpp) b12397 |
| `inkling` | Inkling 2 Mini | [Unsloth's llama.cpp](https://github.com/unslothai/llama.cpp) b12858-mix |

## Results

Writing speed in tokens per second, before and after, with one user. The Qwen4 numbers are single runs of 200 to 300 written tokens, Bonsai is the mean of 8 tasks per length (its reading speed is a single run), Inkling is a single run per length. Runs differ by 1 to 3 tokens per second.

**The fuller the chat, the bigger the gain.** Time to write an answer of 1,000 tokens in a long chat, calculated from the tables below:

| Model | Tokens in the chat | Original | This fork |
|---|---:|---:|---:|
| Qwen4 35B-A3B | 430k | 12.7 s | **8.5 s** |
| Ternary Bonsai 2.5 27B | 150k | 13.2 s | **10.5 s** |
| Inkling 2 Mini | 200k | 21.7 s | **15.6 s** |

### Qwen4 35B-A3B, 450k context

Both servers ran on the same Linux system, built with the same compiler and flags. The model does not fit on the card: the experts of 32 layers stay in RAM. Each server ran with the best settings we had for it: the original with reading blocks of 1024 and an expert cache of 2850 MiB, this fork with blocks of 2048 and 2380 MiB. The larger blocks explain a part of the faster reading. The long chats were filled with random simple words, so real chats can differ.

| Tokens in the chat | Original | This fork | Gained |
|---:|---:|---:|---:|
| 1k | 111 | **129** | +18 |
| 35k | 106 | **127** | +21 |
| 100k | 101 | **125** | +24 |
| 200k | 95 | **123** | +28 |
| 430k | 79 | **118** | +39 |
| Reading, first 35k | 2,904 | **3,425** | +521 |

Unsloth UD-IQ2_XXS, K/V cache q4_0.

### Ternary Bonsai 2.5 27B, 174k context

| Tokens in the chat | Original | This fork | Gained |
|---:|---:|---:|---:|
| 1k | 133 | **142** | +9 |
| 35k | 112 | **126** | +14 |
| 150k | 76 | **95** | +19 |
| Reading, from 35k to 150k | 719 | **753** | +34 |

Both servers on the same Linux system with the same settings: PTQ1_0 with its MTP draft head, 2 drafts, K/V cache q4_0. Part of the gain needs a model file with a small draft head, which a script in the branch makes from the original file.

### Inkling 2 Mini, 295k context

| Tokens in the chat | Original | This fork | Gained |
|---:|---:|---:|---:|
| 1k | 87-88 | **103-105** | +16 |
| 46k | 73 | **89** | +16 |
| 100k | 61 | **78** | +17 |
| 200k | 46 | **64** | +18 |
| Reading, first 46k | **1,562** | 1,491 | -71 |
| Reading, from 100k to 200k | **764** | 741 | -23 |

Both built on the same Linux system with the same flags from Unsloth's source and from this branch, single runs of 200 written tokens, Unsloth UD-Q2_K_XL, K/V cache q4_0. The original ran with `LLAMA_INKLING_DENSE_NMAX=1`, otherwise it can run out of card memory in long chats. **Reading is a little slower in this fork:** a new chat of 200k tokens takes about 7 seconds longer. At that length the faster writing makes up for it after about 1,100 tokens.

## Will it help on my card?

| Kind of change | Where we expect it to help |
|---|---|
| Less work on the CPU between two tokens | everywhere |
| `--reasoning-min`: the model may not skip its thinking (branch `qwen4`) | everywhere |
| Faster exchange of experts between RAM and card | NVIDIA cards, when a mixture-of-experts model does not fit |
| Several small steps in one CUDA kernel | NVIDIA cards |
| How the work is split on the card | tuned for the RTX 40 series |

Only the RTX 4070 was tested. If you try another card, please open an issue with your numbers, good or bad.

## Build and run

Get the branch of your model:

```
git clone --branch qwen4 --single-branch https://github.com/Quimera996/llama.cpp-boost
```

`BOOST.md` in each branch explains the build, the settings we use and how to measure the difference yourself.

## Do the answers stay the same?

Most changes give exactly the same text and scores with the change on and off. Some kernels add numbers in another order, so the last digits can differ. For those we compared the next-token probabilities on long texts: the difference was as small as the one between two reading block sizes (`-ub`) of the original server. `BOOST.md` says which changes are of this kind.

## How we worked

We made one change at a time and compared the answers with the original's. Most changes were measured on the card one by one, some small ones only together: the commit messages say which. Ideas that did not help were dropped.

## Test system

RTX 4070 12 GB (overclocked: memory +1600 MHz, which gives 11,850 MHz while computing, core +200 MHz, 216 W), Ryzen 9 7900X, one 16 GB stick of DDR5-6000, CachyOS, NVIDIA driver 620.85, CUDA 13.5, GCC 16.2. Without the overclock an earlier Inkling build wrote 92 instead of 102 tokens per second in a short chat, so expect less on a stock card.

## Credits and licence

MIT, like the projects this builds on: llama.cpp by ggml-org and its contributors (among them the pull requests #34747 and #33726), the llama.cpp forks by Unsloth and Prism, and ideas from TernaryNet's fork. Some bundled third-party files have other licences. All notices are kept in each branch.
