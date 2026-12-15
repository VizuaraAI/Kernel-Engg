/******************************************************************************
 * Copyright (c) 2023, Tri Dao.
 ******************************************************************************/

#pragma once

#include <cuda.h>
#include <cuda_runtime_api.h>
#include <map>
#include <mutex>
#include <utility>
#include <vector>

////////////////////////////////////////////////////////////////////////////////////////////////////

// Persistent tile-count semaphore for the dynamic persistent scheduler (non-varlen causal / local attention).
// The scheduler's last fetch of every launch stores 0 back into the semaphore (see
// DynamicPersistentTileScheduler::prefetch_next_work), so the semaphore does not have to be allocated and
// zeroed by a separate kernel launch on every call. One semaphore per (device, stream): launches on one
// stream run in order, so each launch finds the 0 left by the launch before it; different streams never
// share a semaphore. The buffer holds scheduler state only, never results. It is allocated once, zeroed once
// on its own stream, and deliberately never freed (device memory must not be released from a static
// destructor at process exit). Returns nullptr on any failure; the caller then falls back to a fresh
// zeroed tensor.
inline int* flash_persistent_tile_count_semaphore(cudaStream_t stream) {
    static std::mutex mtx;
    static auto* table = new std::map<std::pair<int, cudaStream_t>, int*>();
    int device = 0;
    if (cudaGetDevice(&device) != cudaSuccess) { return nullptr; }
    // While a CUDA graph is being captured, use FlashAttention-3's own per-call tensor (return nullptr): a captured
    // graph may be replayed on another stream, where it would share this stream's counter with live calls, and a
    // first use during capture would record the zeroing memset below without running it (audit of round 1).
    cudaStreamCaptureStatus capture_status = cudaStreamCaptureStatusNone;
    if (cudaStreamIsCapturing(stream, &capture_status) != cudaSuccess || capture_status != cudaStreamCaptureStatusNone) { return nullptr; }
    std::lock_guard<std::mutex> lock(mtx);
    auto const key = std::make_pair(device, stream);
    auto it = table->find(key);
    if (it != table->end()) { return it->second; }
    void* ptr = nullptr;
    if (cudaMalloc(&ptr, 64) != cudaSuccess) { (void)cudaGetLastError(); return nullptr; }
    if (cudaMemsetAsync(ptr, 0, 64, stream) != cudaSuccess) { (void)cudaGetLastError(); cudaFree(ptr); return nullptr; }
    (*table)[key] = static_cast<int*>(ptr);
    return static_cast<int*>(ptr);
}

// A3r3: workspace of the tail relay (non-causal attention, see StaticPersistentTailRelayScheduler in
// tile_scheduler.hpp). A work tile whose key blocks are divided between two SMs is finished through this buffer: the
// SM that runs the first piece writes its partial output rows (FP32, normalised) and their log-sum-exp into its slot
// and sets the slot's flag; the SM that runs the second piece reads the slot, merges and clears the flag. Every flag
// is 0 again when a launch ends, so the buffer is zeroed once, when it is allocated. One buffer per (device, stream),
// never freed, for the same reasons as the semaphore above. It holds intermediate state of the launch in flight only;
// nothing in it is read by a later launch. Returns nullptr on any failure, during CUDA graph capture, or when a
// buffer exists for this (device, stream) with fewer slots than asked for; the caller then uses FA3's own schedule.
struct FlashTailWorkspace {
    static constexpr int kMaxSlots = 512;                        // one slot per thread block of the grid
    static constexpr int kThreads = 256;                         // consumer threads per block (two warp groups)
    static constexpr int kVecsPerThread = 17;                    // 16 x 4 output values + 1 x (2 log-sum-exps, 2 unused)
    static constexpr size_t kFlagStrideInts = 16;                // one flag per 64-byte line
    static constexpr size_t kHeaderBytes = size_t(kMaxSlots) * kFlagStrideInts * sizeof(int);
    static constexpr size_t kSlotBytes = size_t(kVecsPerThread) * kThreads * 16;
};

inline float* flash_persistent_tail_workspace(cudaStream_t stream, int num_slots) {
    static std::mutex mtx;
    static auto* table = new std::map<std::pair<int, cudaStream_t>, std::pair<float*, int>>();
    if (num_slots <= 0 || num_slots > FlashTailWorkspace::kMaxSlots) { return nullptr; }
    int device = 0;
    if (cudaGetDevice(&device) != cudaSuccess) { return nullptr; }
    cudaStreamCaptureStatus capture_status = cudaStreamCaptureStatusNone;
    if (cudaStreamIsCapturing(stream, &capture_status) != cudaSuccess || capture_status != cudaStreamCaptureStatusNone) { return nullptr; }
    std::lock_guard<std::mutex> lock(mtx);
    auto const key = std::make_pair(device, stream);
    auto it = table->find(key);
    if (it != table->end()) { return it->second.second >= num_slots ? it->second.first : nullptr; }
    void* ptr = nullptr;
    size_t const bytes = FlashTailWorkspace::kHeaderBytes + size_t(num_slots) * FlashTailWorkspace::kSlotBytes;
    if (cudaMalloc(&ptr, bytes) != cudaSuccess) { (void)cudaGetLastError(); return nullptr; }
    if (cudaMemsetAsync(ptr, 0, FlashTailWorkspace::kHeaderBytes, stream) != cudaSuccess) { (void)cudaGetLastError(); cudaFree(ptr); return nullptr; }
    (*table)[key] = std::make_pair(static_cast<float*>(ptr), num_slots);
    return static_cast<float*>(ptr);
}

////////////////////////////////////////////////////////////////////////////////////////////////////

struct Qkv_params {
    using index_t = int64_t;
    // The QKV matrices.
    void *__restrict__ q_ptr;
    void *__restrict__ k_ptr;
    void *__restrict__ v_ptr;

    // The stride between rows of the Q, K and V matrices.
    index_t q_batch_stride;
    index_t k_batch_stride;
    index_t v_batch_stride;
    index_t q_row_stride;
    index_t k_row_stride;
    index_t v_row_stride;
    index_t q_head_stride;
    index_t k_head_stride;
    index_t v_head_stride;
    index_t v_dim_stride;

    // The number of heads.
    int h, h_k;
};

////////////////////////////////////////////////////////////////////////////////////////////////////

struct Flash_fwd_params : public Qkv_params {
    using index_t = int64_t;

    // The O matrix (output).
    void * __restrict__ o_ptr;
    void * __restrict__ oaccum_ptr;

    // The stride between rows of O.
    index_t o_batch_stride;
    index_t o_row_stride;
    index_t o_head_stride;

    // The pointer to the softmax sum.
    void * __restrict__ softmax_lse_ptr;
    void * __restrict__ softmax_lseaccum_ptr;

    // For FP8 scaling
    float * __restrict__ q_descale_ptr;
    float * __restrict__ k_descale_ptr;
    float * __restrict__ v_descale_ptr;
    index_t q_descale_batch_stride;
    index_t q_descale_head_stride;
    index_t k_descale_batch_stride;
    index_t k_descale_head_stride;
    index_t v_descale_batch_stride;
    index_t v_descale_head_stride;

    // The dimensions.
    int b, seqlen_q, seqlen_k, seqlen_knew, d, seqlen_q_rounded, seqlen_k_rounded, d_rounded, rotary_dim;
    int total_q, total_k, total_knew;
    int b_k;  // When having KV cache and with cache_batch_idx, K & V might have larger batch size than Q
    int dv, dv_rounded;  // For the case where V headdim is different from Q/K headdim

    // The scaling factors for the kernel.
    float scale_softmax;
    float softcap;

    // array of length b+1 holding starting offset of each sequence.
    int * __restrict__ cu_seqlens_q;
    int * __restrict__ cu_seqlens_k;
    int * __restrict__ cu_seqlens_knew;
    int * __restrict__ leftpad_k;

    // If provided, the actual length of each q/k sequence.
    int *__restrict__ seqused_q;
    int *__restrict__ seqused_k;

    // The stride between rows of Oaccum.
    index_t oaccum_split_stride;
    index_t oaccum_batch_stride;
    index_t oaccum_row_stride;
    index_t oaccum_head_stride;

    // The stride between rows of LSEaccum.
    index_t lseaccum_split_stride;
    index_t lseaccum_batch_stride;
    index_t lseaccum_head_stride;

    // The K_new and V_new matrices.
    void * __restrict__ knew_ptr;
    void * __restrict__ vnew_ptr;

    // The stride between rows of the Q, K and V matrices.
    index_t knew_batch_stride;
    index_t vnew_batch_stride;
    index_t knew_row_stride;
    index_t vnew_row_stride;
    index_t knew_head_stride;
    index_t vnew_head_stride;

    void *__restrict__ qv_ptr;
    index_t qv_batch_stride;
    index_t qv_row_stride;
    index_t qv_head_stride;

    // The cos and sin matrices for rotary embedding.
    void * __restrict__ rotary_cos_ptr;
    void * __restrict__ rotary_sin_ptr;
    int *__restrict__ seqlens_rotary;

    // The indices to index into the KV cache.
    int * __restrict__ kv_batch_idx;

    // Paged KV cache
    int * __restrict__ page_table;
    index_t page_table_batch_stride;
    int page_size;
    int num_pages;
    bool pagedkv_tma;

    // The dropout probability (probability of keeping an activation).
    float p_dropout;
    // uint32_t p_dropout_in_uint;
    // uint16_t p_dropout_in_uint16_t;
    uint8_t p_dropout_in_uint8_t;

    // Scale factor of 1 / (1 - p_dropout).
    float rp_dropout;

    // Local window size
    int window_size_left, window_size_right;
    int attention_chunk;

    // Pointer to the RNG seed (idx 0) and offset (idx 1).
    uint64_t * rng_state;

    bool is_bf16;
    bool is_fp32;
    bool is_e4m3;
    bool is_causal;
    bool is_local;

    bool is_rotary_interleaved;

    int num_splits;  // For split-KV version
    bool pack_gqa;

    int * __restrict__ tile_count_semaphore;
    int * __restrict__ num_m_blocks_ptr;
    // int * __restrict__ num_n_blocks_ptr;
    int * __restrict__ num_splits_dynamic_ptr;
    int * __restrict__ varlen_batch_idx_ptr; // virtual -> actual
    int * __restrict__ num_nheads_in_l2_ptr;
    bool skip_scheduler_metadata_computation;
    bool varlen_sort_batches;
    int tile_count_semaphore_offset;
    bool head_swizzle;
    bool prepare_varlen_pdl;

    int arch;
    int num_sm;

    // A3r3: workspace of the tail relay for this launch, or nullptr. Set in run_mha_fwd_ on every call.
    float * __restrict__ tail_ws;
    // A5r4 (relay in two launches): first launch, FA3's kernel on work tiles [0, tail_tile_limit) only (0: all
    // tiles); second launch, the relay kernel on the remaining tiles only (tail_relay_only != 0).
    int tail_tile_limit;
    int tail_relay_only;
};

////////////////////////////////////////////////////////////////////////////////////////////////////

struct Flash_bwd_params : public Flash_fwd_params {
    using index_t = int64_t;

    // The dO and dQKV matrices.
    void *__restrict__ do_ptr;
    void *__restrict__ dq_ptr;
    void *__restrict__ dk_ptr;
    void *__restrict__ dv_ptr;

    // To accumulate dQ
    void *__restrict__ dq_accum_ptr;
    void *__restrict__ dk_accum_ptr;
    void *__restrict__ dv_accum_ptr;

    // // To accumulate dK and dV in case we're splitting the bwd along seqlen_q
    // dimension void *__restrict__ dk_accum_ptr; void *__restrict__
    // dv_accum_ptr;

    // The stride between rows of the dO, dQ, dK and dV matrices.
    index_t do_batch_stride;
    index_t do_row_stride;
    index_t do_head_stride;
    index_t dq_batch_stride;
    index_t dk_batch_stride;
    index_t dv_batch_stride;
    index_t dq_row_stride;
    index_t dk_row_stride;
    index_t dv_row_stride;
    index_t dq_head_stride;
    index_t dk_head_stride;
    index_t dv_head_stride;

    // The pointer to the softmax d sum.
    void *__restrict__ dsoftmax_sum;
    void *__restrict__ softmax_lse_log2_ptr;

    int *__restrict__ dq_semaphore;
    int *__restrict__ dk_semaphore;
    int *__restrict__ dv_semaphore;

    bool deterministic;
    index_t dq_accum_split_stride;
};

////////////////////////////////////////////////////////////////////////////////////////////////////

template <int Arch, typename T, int kHeadDim, int kHeadDimV, bool Split, bool PagedKVNonTMA, bool Has_softcap, bool PackGQA>
void run_mha_fwd_(Flash_fwd_params &params, cudaStream_t stream);
void prepare_varlen_num_blocks(Flash_fwd_params &params, cudaStream_t stream, bool packgqa, int blockM, int blockN, bool enable_pdl);
template <int Arch, typename T, int kHeadDim, bool Has_softcap>
void run_mha_bwd_(Flash_bwd_params &params, cudaStream_t stream);
template <typename T, typename Tpartial, int kBlockK>
void run_mha_fwd_combine_(Flash_fwd_params &params, cudaStream_t stream, bool enable_pdl);
