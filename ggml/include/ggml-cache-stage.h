#pragma once

// The memory through which the device gets experts that it cannot read: the host memory of a MoE cache is pageable (e.g. mmap'd).
//
// ggml_internal_cache_assign writes a request with the missing experts of a layer to this struct, in pinned memory.
// A thread of the application (llama_moe_stage) copies them to the staging rows, also pinned, and advances done.
// ggml_internal_cache_fill_staged waits for each piece on the device and copies it to the cache.
//
// One request is open at a time: the assign ops that share a stage run in order, each after the fill of the one before it.
// Each side writes its data before the field that announces it.
//
// The waits of all the copies of a graph share one budget: Windows resets a device that does not respond for 2 s, and it can count that
// for several kernels together. When the budget is used up the device gives up, for the rest of the graph.

#include <stdint.h>

#define GGML_CACHE_STAGE_MAX_ROWS  256 // experts of a request
#define GGML_CACHE_STAGE_MAX_BANKS 4   // tensors per expert
#define GGML_CACHE_STAGE_BUDGET_US 800000 // time that the staged copies of a graph can take
#define GGML_CACHE_STAGE_ALIGN     64  // of the parts of a staging row, one part per bank, in the order of the banks

struct ggml_cache_stage {
    // written by the device: the request, then its ticket (never 0, each request has the next one)
    alignas(64) uint32_t ticket;
    alignas(64) int32_t  layer;
    int32_t              n_rows;
    int32_t              experts[GGML_CACHE_STAGE_MAX_ROWS];

    // written by the device: ticket of a request that was not served in time, 0 if none
    // the results after it are invalid, and the device makes no more requests
    alignas(64) uint32_t failed;

    // time that the staged copies of the graph took so far: added up by the device, set to 0 by the host before a graph, while the device is idle
    alignas(64) uint32_t spent_us;

    // written by the host: the ticket in the high half, the pieces that are in the staging rows in the low half
    // piece = row*n_banks + bank, in this order
    alignas(64) uint64_t done;
};

#define GGML_CACHE_STAGE_ROWS_OFFSET 4096 // the staging rows follow the struct at this offset

static_assert(sizeof(ggml_cache_stage) <= GGML_CACHE_STAGE_ROWS_OFFSET, "the staging rows overlap the request");
