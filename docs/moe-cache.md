# MoE cache

When the experts of MoE layers stay in host memory (`-cmoe`, `-ncmoe`, `-ot`), the MoE cache keeps the most used ones in device memory for small batches (decode, speculative decoding). Large batches still upload the experts they use.

The experts can also be in a CPU buffer that is not host memory, for example a buffer type of the application that reads them from a file on demand. The cache reads them with `ggml_backend_tensor_get`. The scheduler cannot read them, so every ubatch must go through the cache: `-ub` and `-np` of at most 32, a cache with `min(n_ubatch*n_expert_used, n_expert)` slots in each group of layers (see the log of the cache), and a cache size above 0. Otherwise, the context creation fails. The CPU does not compute a share of the misses. The CPU extra buffer types (repacked weights) cannot be read back, so their layers are not cached.

| Argument | |
|---|---|
| `--moe-cache-mib N` | cache size in MiB, split among the GPUs like the layers (default: 0, disabled) |
| `--moe-cache-cpu-share F` | share of the cache misses computed on the CPU from the host experts instead of uploaded, once the cache is full (default: 0) |
| `--moe-cache-fit` | pick the arguments that are not given, see [Picking the arguments](#picking-the-arguments) |

With the CUDA backend and host experts that are loaded into pinned memory (`-lm none`, `-lm mlock`, `-lm dio`), batches of up to 8 tokens look up the cache and copy the missing experts on the device, within the graph, without a round trip to the host per layer. With a CPU share, the device picks the misses left to the CPU and passes them to the host from within the graph; the CPU computes them while the device computes the other experts. This needs all the cached layers on one device and threads (`-t`, `-tb`) that leave at least 2 CPUs free. When other programs use all the CPUs it is much slower than the lookup on the host. `LLAMA_MOE_CACHE_IN_GRAPH=0` turns it off.

In `llama-server`, experts that are not in pinned memory (`-lm mmap`, `--no-host`, the default `-lm auto` on Linux, or more experts than can be pinned) are looked up within the graph too, without a CPU share. The device cannot read them, so it writes the list of the missing experts to pinned memory, a thread of the MoE cache copies them to a staging buffer in pinned memory, and a kernel on the device waits for each of them and copies it to the cache. A lookup without a miss does not involve the host. The buffer holds the experts of 8 tokens (e.g. 54 MiB for 64 experts of 0.85 MiB). The thread polls while a graph runs, which keeps one CPU busy during generation.

The device looks up the cache only while few of the missing experts come from the disk. The evidence are the copies of missing experts: after 100 graphs in a row with lookups of the host whose copies took at most 50 ms per token, the device looks up the cache, and the host takes over again at the first graph above that. `LLAMA_MOE_CACHE_SLOW_MS` sets this limit. At exit the log has the number of graphs by the time of their copies per token. The count starts again with a new context and after 10 minutes without a graph. Batches of 2 to 8 tokens, which have several times the misses of one token, are always looked up on the host.

The copies of one graph can take 800 ms in total, because Windows resets a device that does not respond for 2 s (the driver on Linux has a watchdog of its own for devices with a display). If they take longer, the device gives up: the results of the batch are invalid, and so is what it wrote to the memory of the context. The experts that the graph used are removed from the cache and `llama_process` returns -4 before anything can be sampled. `llama-server` then goes back to the last context checkpoint of the request, computes the tokens after it again with the lookup on the host, and goes on with the reply. Without a checkpoint it computes the whole prompt again. Other applications look up these experts on the host, unless they set `llama_context_params::moe_cache_staged`: then they must restore a state from before the batch, or clear the sequences, when `llama_process` returns -4. A request that cannot be computed again (e.g. with an image, or for several completions) ends with an error, the others go on.

With `LLAMA_MOE_CACHE_STAGED=2` the device looks up the cache from the first graph on, also for small batches and after slow graphs, e.g. for a benchmark. A timeout is handled in the same way.

The host also does the lookup, as before, when the experts are read with direct I/O (see below; this is decided when the model is loaded, from the free RAM), with a CPU share, or when the threads (`-t`) leave fewer than 2 CPUs free. The log says at load `MoE cache lookup of N layers: on the device` or `on the host`, with the reason, as a warning when more free RAM or fewer threads would help. `LLAMA_MOE_CACHE_STAGED=0` turns off only this.

The cache hits run on the device. With `--moe-cache-cpu-share F` the CPU computes a share `F` of the misses while the device computes the hits and uploads the other misses into the cache. This is faster when the CPU reads the host experts faster than the device can upload them, for example with fast RAM, a PCIe 4 link or experts that are not in pinned memory. The host experts are pinned with `-lm none`, `-lm mlock` and `-lm dio`, unless `--no-host`. With the default `-lm auto` they are mmap'd, and with CUDA on Windows the cache pins the experts it caches in place, without a second copy, up to half of the RAM minus 4 GiB (divided among the GPUs in use). `-lm mmap`, `--no-host` or `GGML_CUDA_REGISTER_HOST=0` keeps them pageable. The device uploads pinned experts at the full speed of the link, so the CPU share often does not help then. Until the cache is full every miss is uploaded, so the cache fills as fast as without the CPU share. The best share depends on the machine, the model and the cache size.

## Models larger than the RAM

When the model does not fit in RAM, the experts that are not in the page cache are read from the disk when they are uploaded. Through mmap, these reads are page faults: the upload takes them one at a time, far below the speed of the disk, and faults from more threads wait on the page cache lock of the model file.

So when the unpinned mmap'd host experts are more than 1.2 times the available memory (the smaller of the available RAM and the cgroup limit), the MoE cache reads them with direct I/O instead:

| Platform | Direct I/O | Staging buffer |
|---|---|---|
| Linux | `O_DIRECT` | pinned, 64 MiB per GPU |
| Windows | unbuffered overlapped reads | pinned, 64 MiB per GPU |
| iOS | `F_NOCACHE` | CPU buffer (unified memory), 64 MiB per GPU |

8 threads read the experts into a ring of slots, and each slot is uploaded as soon as its read is done, so the reads overlap the uploads. This applies to the cache misses and to the experts uploaded for large batches (prompt processing), and only to unpinned experts that are mmap'd (experts pinned in place upload directly from RAM).

Closer to the limit, the page cache still holds most of the experts used in decode, so mmap stays faster there. To override the choice:

- `LLAMA_MOE_CACHE_DIRECT_IO=0` keeps the reads through mmap
- `LLAMA_MOE_CACHE_DIRECT_IO=1` uses direct I/O for the unpinned experts whatever the model size

## Picking the arguments

`--moe-cache-fit` picks the arguments from the free memory and the CPUs when the model is loaded. An argument that you give is kept. The choices are logged in one block, with a command line that gives the same result.

```bash
build/bin/llama-server -m model.gguf --moe-cache-fit
```

| Argument | Choice |
|---|---|
| experts in host memory | none and no cache, when the model fits in the free device memory with the margin of `--fit-target`; all of them (as `-cmoe`) otherwise |
| `--ubatch-size`, `--batch-size` | A prompt uploads the experts that it uses once per ubatch, so a larger ubatch is faster, and its compute buffers take memory from the cache. Where the cache keeps experts in the compute buffers while only small ubatches run (CUDA and HIP, up to 31 sequences), that memory is not lost during generation: the largest of 8192, 4096, 2048 and 1024 whose larger compute buffers take at most half of the memory left for the cache, and `--batch-size` is raised to it. A given `--batch-size` is kept and limits the ubatch. On other devices: `--batch-size` (at most 2048), when they take at most a quarter; else 1024 by the same test. With a given `--moe-cache-mib`: the largest of these that leaves the margin of `--fit-target` on every device with that cache in place. The ubatch of a draft or MTP context does not grow with it, unless `--spec-draft-n-ubatch` is given: that context has no MoE cache, so it uploads no experts per ubatch, and its larger compute buffers would take memory from the cache of the main context |
| `--load-mode` | `none`, with the CUDA backend and when the host weights and 4 GiB more fit in the available RAM: the host experts are in pinned memory, which the lookup within the graph needs. `dio` when the RAM cannot hold the file in the page cache next to the pinned copy. Tensors that are read on demand (`--lazy-mode`) are not loaded and do not count |
| `--moe-cache-cpu-share` | not picked, it stays 0 unless you give it: whether the CPU helps with the misses depends on the machine. While the cache holds less than half of the host experts during generation, with the compute buffers that it uses, the log names the script below, which measures it. Not on an integrated GPU, and not when the host experts do not fit in the available RAM |
| `--threads`, `--threads-batch` | lowered to the number of CPUs minus 2, if they are higher, a `--moe-cache-cpu-share` is given and it can run within the graph |
| `--moe-cache-mib` | the free device memory minus the model, the context, the compute buffers and the margin of `--fit-target`. With several devices the cache splits its size among them like the layers, by `--tensor-split` if it is given and by their free memory otherwise: the size is the largest that leaves the margin on each of them |

The CPU share is not measured when the model is loaded: the best value is higher when the RAM is fast against the link to the device, lower when it is slow, and 0 on some machines. The script below measures it, with the lookup on the host.

Put the script in front of your server command:

```bash
python3 scripts/moe-cache-tune.py -- build/bin/llama-server -m model.gguf -cmoe -t 8 -c 32768
```

It starts the server 6 times, at two cache sizes × shares 0, 0.5 and 0.95, and times the generation of a few thousand tokens. That takes a few minutes, mostly model loading.

From these runs it fits the upload and CPU speeds of the machine, then replays the routing of all the runs through a copy of the cache logic for other sizes and shares. It prints the measured speeds, the predicted t/s and the recommended arguments: the lowest share within 5% of the fastest.

- **Server command:** keep your own arguments (`-t`, `-c`, expert placement, load mode); the speeds and the free device memory depend on them.
- **`--max-mib N`:** tunes a smaller cache than what fits on the device. The runs in `--out` are reused while the command stays the same, so trying another value is instant.
- **`--markdown`:** prints Markdown tables to paste in a PR.

## Environment variables

| Variable | Default | Effect |
|---|---|---|
| `LLAMA_MOE_CACHE_WARMUP` | on | `0`: do not fill the cache with whole layers, front to back, when the context is created |
| `LLAMA_MOE_CACHE_IN_GRAPH` | on, where it applies (see above) | `0`: look up the cache on the host for all ubatches |
| `LLAMA_MOE_CACHE_STAGED` | on in `llama-server`, where it applies (see above) | `1`: on in any application, also if it does not handle the return value -4; `0`: look up the cache on the host when some experts of a group of layers are not in pinned memory; `2`: on the device in any case (see above) |
| `LLAMA_MOE_CACHE_SLOW_MS` | `50` | time per token of the copies of missing experts in one graph, above which the host looks up the experts that are not in pinned memory (see above) |
| `LLAMA_MOE_CACHE_FAIL_EVERY` | unset | for tests: after this many graphs with staged copies the next copy times out |
| `LLAMA_MOE_CACHE_CHECK` | `0` | for debugging, slow: after each ubatch that looks up the cache within the graph, do its lookups again on the host and abort if the state of the cache on the device differs, or if the cached experts that the ubatch used do not have the bytes of the host experts. `2`: compare all the cached experts of its layers. At exit the log has the number of graphs and staged copies that were checked. It looks at the cache after the graph, so it cannot see that a slot was read before its copy was complete: for that, compare the logits with those of `LLAMA_MOE_CACHE_STAGED=0` |
| `LLAMA_MOE_CACHE_DIRECT_IO` | by the model size, see [Models larger than the RAM](#models-larger-than-the-ram) | `0`: always read through mmap; `1`: always use direct I/O for the unpinned experts |
| `LLAMA_MOE_CACHE_TRACE` | unset | `<file>`: write the routing trace that `scripts/moe-cache-tune.py` replays; turns off the lookup within the graph |
