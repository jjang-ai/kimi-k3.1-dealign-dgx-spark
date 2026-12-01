#!/usr/bin/env python3
from __future__ import annotations

import ast
import os

import sglang

SGL_PKG = os.path.dirname(sglang.__file__)
MARK_PY = "# KIMI_KDA_FUSED_SM121_PATCH"
MARK_CU = "// KIMI_KDA_FUSED_SM121_PATCH"

def patch_py(rel: str, edits: list[tuple[str, str]]) -> None:
    p = os.path.join(SGL_PKG, rel)
    s = open(p, "r", encoding="utf-8").read()
    if MARK_PY in s:
        print(f"[kimi-kda-fused] already patched: {rel}")
        return
    for a, b in edits:
        n = s.count(a)
        assert n == 1, f"[kimi-kda-fused] anchor {n}x in {rel}:\n{a[:200]}"
        s = s.replace(a, b, 1)
    s = f"{MARK_PY}\n" + s
    ast.parse(s)
    open(p, "w", encoding="utf-8").write(s)
    print(f"[kimi-kda-fused] patched {rel}")

def patch_cu(rel: str, edits: list[tuple[str, str]]) -> None:
    p = os.path.join(SGL_PKG, rel)
    s = open(p, "r", encoding="utf-8").read()
    if MARK_CU in s:
        print(f"[kimi-kda-fused] already patched: {rel}")
        return
    for a, b in edits:
        n = s.count(a)
        assert n == 1, f"[kimi-kda-fused] anchor {n}x in {rel}:\n{a[:200]}"
        s = s.replace(a, b, 1)
    s = f"{MARK_CU}\n" + s
    open(p, "w", encoding="utf-8").write(s)
    print(f"[kimi-kda-fused] patched {rel}")

patch_py(
    "kernels/ops/attention/kda_fused_decode.py",
    [
        (
            "SUPPORTED_HEADS = {3, 6, 8, 12, 16}",
            "SUPPORTED_HEADS = {3, 6, 8, 12, 16, 24}",
        ),
        (
            "and ssm_states.dtype == torch.float32",
            "and ssm_states.dtype in (torch.float32, torch.bfloat16)",
        ),
    ],
)

patch_py(
    "srt/layers/attention/linear/kda_backend.py",
    [
        (
            "batch_size != 1 or not (get_platform().is_sm90 or get_platform().is_sm100)",
            "batch_size != 1 or not (get_platform().is_sm90 or get_platform().is_sm100 or get_platform().is_sm120)",
        ),
    ],
)

patch_cu(
    "kernels/jit/csrc/attention/kda_fused_decode.cuh",
    [
        (
            """template <bool kUseCacheGlobalStore, bool kStreamingStore = false>
SGL_DEVICE void store_state_float4(float* ptr, float4 value) {
  if constexpr (kStreamingStore) {
    __stcs(reinterpret_cast<float4*>(ptr), value);
  } else if constexpr (kUseCacheGlobalStore) {
    __stcg(reinterpret_cast<float4*>(ptr), value);
  } else {
    *reinterpret_cast<float4*>(ptr) = value;
  }
}

template <int kCopyThreads>
SGL_DEVICE void
cp_async_state_chunk_for(float* s_state, const float* state, int slot, int i_hv, int64_t state_slot_stride, int chunk) {
  constexpr int kFloat4PerChunk = kChunkV * kDimK / 4;
  const int tid = threadIdx.x;
  const int stage = chunk & 1;
  const int v_base = chunk * kChunkV;
  const int64_t slot_base = static_cast<int64_t>(slot) * state_slot_stride;
  for (int linear4 = tid; linear4 < kFloat4PerChunk; linear4 += kCopyThreads) {
    const int elem = linear4 * 4;
    const int row = elem / kDimK;
    const int k = elem - row * kDimK;
    float* dst = s_state + (stage * kChunkV + row) * kDimK + k;
    const float* src = state + slot_base + ((i_hv * kDimV + v_base + row) * kDimK + k);
    ptx::cp_async_cg_16b(dst, src);
  }
  ptx::cp_async_commit_group();
}

SGL_DEVICE void
cp_async_state_chunk(float* s_state, const float* state, int slot, int i_hv, int64_t state_slot_stride, int chunk) {
  cp_async_state_chunk_for<kThreads>(s_state, state, slot, i_hv, state_slot_stride, chunk);
}

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
#define KDA_FUSED_DECODE_HAS_TMA 1
#else
#define KDA_FUSED_DECODE_HAS_TMA 0
#endif

// 1D TMA bulk copy gmem -> smem; the issuing thread arrives with expect-tx on
// the mbarrier, completion is observed via ptx::mbar_wait_parity.
template <int kStageChunkV, bool kEvictFirst = false>
SGL_DEVICE void tma_state_chunk_stage(
    float* s_state,
    const float* state,
    int slot,
    int i_hv,
    int64_t state_slot_stride,
    int chunk,
    int stage,
    uint64_t* bar) {
  constexpr uint32_t kBytes = kStageChunkV * kDimK * sizeof(float);
  float* dst = s_state + stage * kStageChunkV * kDimK;
  // 16B-aligned for any slot iff state_slot_stride*sizeof(float) % 16 == 0
  // (host gates TMA off otherwise); the intra-slot chunk offset is a multiple
  // of kStageChunkV*kDimK*4, always 16B-aligned.
  const int64_t slot_base = static_cast<int64_t>(slot) * state_slot_stride;
  const float* src = state + slot_base + ((i_hv * kDimV + chunk * kStageChunkV) * kDimK);""",
            """SGL_DEVICE float4 load_state_vec4(const float* ptr) {
  return *reinterpret_cast<const float4*>(ptr);
}

SGL_DEVICE float4 load_state_vec4(const __nv_bfloat16* ptr) {
  const uint2 u = *reinterpret_cast<const uint2*>(ptr);
  const __nv_bfloat162* b = reinterpret_cast<const __nv_bfloat162*>(&u);
  const float2 f0 = __bfloat1622float2(b[0]);
  const float2 f1 = __bfloat1622float2(b[1]);
  return make_float4(f0.x, f0.y, f1.x, f1.y);
}

template <bool kUseCacheGlobalStore, bool kStreamingStore = false>
SGL_DEVICE void store_state_float4(float* ptr, float4 value) {
  if constexpr (kStreamingStore) {
    __stcs(reinterpret_cast<float4*>(ptr), value);
  } else if constexpr (kUseCacheGlobalStore) {
    __stcg(reinterpret_cast<float4*>(ptr), value);
  } else {
    *reinterpret_cast<float4*>(ptr) = value;
  }
}

template <bool kUseCacheGlobalStore, bool kStreamingStore = false>
SGL_DEVICE void store_state_float4(__nv_bfloat16* ptr, float4 value) {
  __nv_bfloat162 b[2] = {
      __floats2bfloat162_rn(value.x, value.y),
      __floats2bfloat162_rn(value.z, value.w),
  };
  const uint2 u = *reinterpret_cast<const uint2*>(b);
  if constexpr (kStreamingStore) {
    __stcs(reinterpret_cast<uint2*>(ptr), u);
  } else if constexpr (kUseCacheGlobalStore) {
    __stcg(reinterpret_cast<uint2*>(ptr), u);
  } else {
    *reinterpret_cast<uint2*>(ptr) = u;
  }
}

template <int kCopyThreads, typename StateT = float>
SGL_DEVICE void
cp_async_state_chunk_for(StateT* s_state, const StateT* state, int slot, int i_hv, int64_t state_slot_stride, int chunk) {
  constexpr int kElemPer16B = 16 / sizeof(StateT);
  constexpr int kSegPerChunk = kChunkV * kDimK / kElemPer16B;
  const int tid = threadIdx.x;
  const int stage = chunk & 1;
  const int v_base = chunk * kChunkV;
  const int64_t slot_base = static_cast<int64_t>(slot) * state_slot_stride;
  for (int linear = tid; linear < kSegPerChunk; linear += kCopyThreads) {
    const int elem = linear * kElemPer16B;
    const int row = elem / kDimK;
    const int k = elem - row * kDimK;
    StateT* dst = s_state + (stage * kChunkV + row) * kDimK + k;
    const StateT* src = state + slot_base + ((i_hv * kDimV + v_base + row) * kDimK + k);
    ptx::cp_async_cg_16b(dst, src);
  }
  ptx::cp_async_commit_group();
}

template <typename StateT = float>
SGL_DEVICE void
cp_async_state_chunk(StateT* s_state, const StateT* state, int slot, int i_hv, int64_t state_slot_stride, int chunk) {
  cp_async_state_chunk_for<kThreads, StateT>(s_state, state, slot, i_hv, state_slot_stride, chunk);
}

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
#define KDA_FUSED_DECODE_HAS_TMA 1
#else
#define KDA_FUSED_DECODE_HAS_TMA 0
#endif

template <int kStageChunkV, bool kEvictFirst = false, typename StateT = float>
SGL_DEVICE void tma_state_chunk_stage(
    StateT* s_state,
    const StateT* state,
    int slot,
    int i_hv,
    int64_t state_slot_stride,
    int chunk,
    int stage,
    uint64_t* bar) {
  constexpr uint32_t kBytes = kStageChunkV * kDimK * sizeof(StateT);
  StateT* dst = s_state + stage * kStageChunkV * kDimK;
  const int64_t slot_base = static_cast<int64_t>(slot) * state_slot_stride;
  const StateT* src = state + slot_base + ((i_hv * kDimV + chunk * kStageChunkV) * kDimK);""",
        ),
        (
            "    bool kUsePDL = false,\n    bool kStreamState = false>",
            "    bool kUsePDL = false,\n    bool kStreamState = false,\n    typename StateT = float>",
        ),
        (
            "    float* __restrict__ state,  // [slots, HV, 128, 128] recurrent KDA state h, inner [V,K] contiguous, slot pitch =",
            "    StateT* __restrict__ state,  // [slots, HV, 128, 128] recurrent KDA state h (fp32 or bf16), slot pitch =",
        ),
        (
            "  extern __shared__ __align__(16) float s_state[];",
            "  extern __shared__ __align__(16) unsigned char s_state_raw[];\n  StateT* s_state = reinterpret_cast<StateT*>(s_state_raw);",
        ),
        (
            "    const float* state_stage = s_state + (kUseTmaLoad ? (chunk % kTmaStages) : (chunk & 1)) * kChunkV * kDimK;",
            "    const StateT* state_stage = s_state + (kUseTmaLoad ? (chunk % kTmaStages) : (chunk & 1)) * kChunkV * kDimK;",
        ),
        (
            """      const float4 raw_h_a = *reinterpret_cast<const float4*>(state_stage + v_row_a * kDimK + k_base);
      const float4 raw_h_b = *reinterpret_cast<const float4*>(state_stage + v_row_b * kDimK + k_base);""",
            """      const float4 raw_h_a = load_state_vec4(state_stage + v_row_a * kDimK + k_base);
      const float4 raw_h_b = load_state_vec4(state_stage + v_row_b * kDimK + k_base);""",
        ),
        (
            """template <
    int kFixedHeads,
    bool kUseLowerBound,
    bool kUsePDL,
    bool kUseTmaLoad = false,
    int kTmaStages = kNumChunks,
    bool kStreamState = false>
constexpr auto kda_fused_decode_k3_kernel = kda_decode_fusion_many_heads_kernel<
    /*kApplyOnorm=*/true,
    /*kUseStaticDecodeLayout=*/true,
    /*kFixedHeads=*/kFixedHeads,
    /*kFixedValueHeads=*/kFixedHeads,
    /*kUseHeadGrid=*/true,
    /*kAccumulateOnormSumsq=*/false,
    /*kUseActiveQkReduction=*/false,
    /*kUseCacheGlobalStore=*/false,
    /*kComputeOutputBeforeStore=*/false,
    /*kSkipWarpSync=*/false,
    /*kPreloadOnormParams=*/true,
    /*kPrefetchNextStateChunk=*/true,
    /*kUseActiveOnormReduction=*/true,
    /*kUpdateConvState=*/true,
    kUseLowerBound,
    /*kApplyBetaSigmoid=*/true,
    kUseTmaLoad,
    kTmaStages,
    kUsePDL,
    kStreamState>;

template <int kFixedHeads, bool kUsePDL, bool kStreamState = false>
auto select_kda_fused_decode_k3_kernel(bool use_lower_bound, int tma_stages) {
  if (tma_stages == 3) {
    return use_lower_bound ? kda_fused_decode_k3_kernel<kFixedHeads, true, kUsePDL, true, 3, kStreamState>
                           : kda_fused_decode_k3_kernel<kFixedHeads, false, kUsePDL, true, 3, kStreamState>;
  }
  if (tma_stages == 4) {
    return use_lower_bound ? kda_fused_decode_k3_kernel<kFixedHeads, true, kUsePDL, true, 4, kStreamState>
                           : kda_fused_decode_k3_kernel<kFixedHeads, false, kUsePDL, true, 4, kStreamState>;
  }
  return use_lower_bound ? kda_fused_decode_k3_kernel<kFixedHeads, true, kUsePDL, false, kNumChunks, kStreamState>
                         : kda_fused_decode_k3_kernel<kFixedHeads, false, kUsePDL, false, kNumChunks, kStreamState>;
}""",
            """template <
    int kFixedHeads,
    bool kUseLowerBound,
    bool kUsePDL,
    bool kUseTmaLoad = false,
    int kTmaStages = kNumChunks,
    bool kStreamState = false,
    typename StateT = float>
constexpr auto kda_fused_decode_k3_kernel = kda_decode_fusion_many_heads_kernel<
    /*kApplyOnorm=*/true,
    /*kUseStaticDecodeLayout=*/true,
    /*kFixedHeads=*/kFixedHeads,
    /*kFixedValueHeads=*/kFixedHeads,
    /*kUseHeadGrid=*/true,
    /*kAccumulateOnormSumsq=*/false,
    /*kUseActiveQkReduction=*/false,
    /*kUseCacheGlobalStore=*/false,
    /*kComputeOutputBeforeStore=*/false,
    /*kSkipWarpSync=*/false,
    /*kPreloadOnormParams=*/true,
    /*kPrefetchNextStateChunk=*/true,
    /*kUseActiveOnormReduction=*/true,
    /*kUpdateConvState=*/true,
    kUseLowerBound,
    /*kApplyBetaSigmoid=*/true,
    kUseTmaLoad,
    kTmaStages,
    kUsePDL,
    kStreamState,
    StateT>;

template <int kFixedHeads, bool kUsePDL, bool kStreamState = false, typename StateT = float>
auto select_kda_fused_decode_k3_kernel(bool use_lower_bound, int tma_stages) {
  if (tma_stages == 3) {
    return use_lower_bound ? kda_fused_decode_k3_kernel<kFixedHeads, true, kUsePDL, true, 3, kStreamState, StateT>
                           : kda_fused_decode_k3_kernel<kFixedHeads, false, kUsePDL, true, 3, kStreamState, StateT>;
  }
  if (tma_stages == 4) {
    return use_lower_bound ? kda_fused_decode_k3_kernel<kFixedHeads, true, kUsePDL, true, 4, kStreamState, StateT>
                           : kda_fused_decode_k3_kernel<kFixedHeads, false, kUsePDL, true, 4, kStreamState, StateT>;
  }
  return use_lower_bound ? kda_fused_decode_k3_kernel<kFixedHeads, true, kUsePDL, false, kNumChunks, kStreamState, StateT>
                         : kda_fused_decode_k3_kernel<kFixedHeads, false, kUsePDL, false, kNumChunks, kStreamState, StateT>;
}""",
        ),
        (
            """    RuntimeCheck(
        kH == 3 || kH == 6 || kH == 8 || kH == 12 || kH == 16,
        "KDA fused decode supports local head counts 3, 6, 8, 12, or 16, got ",
        kH);""",
            """    RuntimeCheck(
        kH == 3 || kH == 6 || kH == 8 || kH == 12 || kH == 16 || kH == 24,
        "KDA fused decode supports local head counts 3, 6, 8, 12, 16, or 24, got ",
        kH);""",
        ),
        (
            """    TensorMatcher({Slots_, kH, 128, 128})
        .with_dtype<fp32_t>()
        .with_device(device)
        .with_strides({-1, 128 * 128, 128, 1})
        .verify(state);""",
            """    const bool is_bf16_state = (state.dtype().code == kDLBfloat && state.dtype().bits == 16);
    if (is_bf16_state) {
      TensorMatcher({Slots_, kH, 128, 128})
          .with_dtype<bf16_t>()
          .with_device(device)
          .with_strides({-1, 128 * 128, 128, 1})
          .verify(state);
    } else {
      TensorMatcher({Slots_, kH, 128, 128})
          .with_dtype<fp32_t>()
          .with_device(device)
          .with_strides({-1, 128 * 128, 128, 1})
          .verify(state);
    }""",
        ),
        (
            """    const bool tma_slot_stride_aligned = (state_slot_stride % 4) == 0;
    if (tma_slot_stride_aligned) {
      // Full-state staging (4 stages, 64KB, sync-free) wins while the grid
      // is small enough that occupancy isn't the limiter; past that the
      // 48KB 3-stage variant (one sync for the single stage reuse) benches
      // fastest.
      tma_stages = B * static_cast<int>(kH) >= 512 ? 3 : 4;
    }
    auto kernel = select_kda_fused_decode_k3_kernel<12, kUsePDL>(use_lower_bound, tma_stages);
    if (kH == 3) {
      kernel = select_kda_fused_decode_k3_kernel<3, kUsePDL>(use_lower_bound, tma_stages);
    } else if (kH == 6) {
      kernel = select_kda_fused_decode_k3_kernel<6, kUsePDL>(use_lower_bound, tma_stages);
    } else if (kH == 8 || kH == 16) {
      // Measured on H200 at 8/16 heads: evict-first state traffic is 1-9%
      // faster up to 1024 (token, head) blocks and 1-2% slower from 1600;
      // Blackwell was not measured with it, so it keeps the default policy.
      const bool stream_state =
          B * static_cast<int>(kH) <= 1024 && host::runtime::get_cc_major(device.unwrap().device_id) == 9;
      if (kH == 8) {
        kernel = stream_state ? select_kda_fused_decode_k3_kernel<8, kUsePDL, true>(use_lower_bound, tma_stages)
                              : select_kda_fused_decode_k3_kernel<8, kUsePDL>(use_lower_bound, tma_stages);
      } else {
        kernel = stream_state ? select_kda_fused_decode_k3_kernel<16, kUsePDL, true>(use_lower_bound, tma_stages)
                              : select_kda_fused_decode_k3_kernel<16, kUsePDL>(use_lower_bound, tma_stages);
      }
    }
    const int smem_stages = tma_stages == 0 ? 2 : tma_stages;
    const size_t smem_bytes = static_cast<size_t>(smem_stages) * kChunkV * kDimK * sizeof(float);
    host::RuntimeDeviceCheck(
        cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, static_cast<int>(smem_bytes)));

    LaunchKernel(dim3(B, kH), dim3(kThreads), device.unwrap(), smem_bytes)
        .enable_pdl(kUsePDL)(
            kernel,
            /*x_q=*/mixed_ptr,
            /*x_k=*/mixed_ptr + kSeg,
            /*x_v=*/mixed_ptr + 2 * kSeg,
            static_cast<const float*>(w_q_t.data_ptr()),
            static_cast<const float*>(w_k_t.data_ptr()),
            static_cast<const float*>(w_v_t.data_ptr()),
            /*bias_q=*/bias_ptr,
            /*bias_k=*/bias_ptr + kSeg,
            /*bias_v=*/bias_ptr + 2 * kSeg,
            /*cs_q=*/cs_ptr,
            /*cs_k=*/cs_ptr + kSeg,
            /*cs_v=*/cs_ptr + 2 * kSeg,
            static_cast<const fp32_t*>(A_log.data_ptr()),
            /*g=*/static_cast<const __nv_bfloat16*>(a.data_ptr()),
            static_cast<const fp32_t*>(dt_bias.data_ptr()),
            /*beta=*/static_cast<const __nv_bfloat16*>(b.data_ptr()),
            static_cast<const __nv_bfloat16*>(onorm_g.data_ptr()),
            static_cast<const fp32_t*>(onorm_weight.data_ptr()),
            static_cast<const int32_t*>(indices.data_ptr()),
            /*cu_seqlens=*/static_cast<const int32_t*>(nullptr),
            static_cast<fp32_t*>(state.data_ptr()),
            static_cast<__nv_bfloat16*>(out.data_ptr()),
            B,
            /*H=*/static_cast<int>(kH),
            /*HV=*/static_cast<int>(kH),
            static_cast<float>(lower_bound),
            static_cast<float>(scale),
            static_cast<float>(onorm_eps),
            mixed_qkv.stride(0),
            a.stride(0),
            b.stride(0),
            onorm_g.stride(0),
            conv_states.stride(0),
            conv_states.stride(1),
            state_slot_stride);""",
            """    const bool tma_slot_stride_aligned = is_bf16_state ? ((state_slot_stride % 8) == 0) : ((state_slot_stride % 4) == 0);
    if (tma_slot_stride_aligned) {
      tma_stages = (!is_bf16_state && B * static_cast<int>(kH) >= 512) ? 3 : 4;
    }
    const int smem_stages = tma_stages == 0 ? 2 : tma_stages;
    auto dispatch_state = [&](auto state_tag) {
      using ST = decltype(state_tag);
      auto kernel = select_kda_fused_decode_k3_kernel<12, kUsePDL, false, ST>(use_lower_bound, tma_stages);
      if (kH == 3) {
        kernel = select_kda_fused_decode_k3_kernel<3, kUsePDL, false, ST>(use_lower_bound, tma_stages);
      } else if (kH == 6) {
        kernel = select_kda_fused_decode_k3_kernel<6, kUsePDL, false, ST>(use_lower_bound, tma_stages);
      } else if (kH == 8) {
        kernel = select_kda_fused_decode_k3_kernel<8, kUsePDL, false, ST>(use_lower_bound, tma_stages);
      } else if (kH == 16) {
        kernel = select_kda_fused_decode_k3_kernel<16, kUsePDL, false, ST>(use_lower_bound, tma_stages);
      } else if (kH == 24) {
        kernel = select_kda_fused_decode_k3_kernel<24, kUsePDL, false, ST>(use_lower_bound, tma_stages);
      }
      const size_t smem_bytes = static_cast<size_t>(smem_stages) * kChunkV * kDimK * sizeof(ST);
      host::RuntimeDeviceCheck(
          cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, static_cast<int>(smem_bytes)));
      LaunchKernel(dim3(B, kH), dim3(kThreads), device.unwrap(), smem_bytes)
          .enable_pdl(kUsePDL)(
              kernel,
              /*x_q=*/mixed_ptr,
              /*x_k=*/mixed_ptr + kSeg,
              /*x_v=*/mixed_ptr + 2 * kSeg,
              static_cast<const float*>(w_q_t.data_ptr()),
              static_cast<const float*>(w_k_t.data_ptr()),
              static_cast<const float*>(w_v_t.data_ptr()),
              /*bias_q=*/bias_ptr,
              /*bias_k=*/bias_ptr + kSeg,
              /*bias_v=*/bias_ptr + 2 * kSeg,
              /*cs_q=*/cs_ptr,
              /*cs_k=*/cs_ptr + kSeg,
              /*cs_v=*/cs_ptr + 2 * kSeg,
              static_cast<const fp32_t*>(A_log.data_ptr()),
              /*g=*/static_cast<const __nv_bfloat16*>(a.data_ptr()),
              static_cast<const fp32_t*>(dt_bias.data_ptr()),
              /*beta=*/static_cast<const __nv_bfloat16*>(b.data_ptr()),
              static_cast<const __nv_bfloat16*>(onorm_g.data_ptr()),
              static_cast<const fp32_t*>(onorm_weight.data_ptr()),
              static_cast<const int32_t*>(indices.data_ptr()),
              /*cu_seqlens=*/static_cast<const int32_t*>(nullptr),
              static_cast<ST*>(state.data_ptr()),
              static_cast<__nv_bfloat16*>(out.data_ptr()),
              B,
              /*H=*/static_cast<int>(kH),
              /*HV=*/static_cast<int>(kH),
              static_cast<float>(lower_bound),
              static_cast<float>(scale),
              static_cast<float>(onorm_eps),
              mixed_qkv.stride(0),
              a.stride(0),
              b.stride(0),
              onorm_g.stride(0),
              conv_states.stride(0),
              conv_states.stride(1),
              state_slot_stride);
    };
    if (is_bf16_state) {
      dispatch_state(__nv_bfloat16{});
    } else {
      dispatch_state(float{});
    }""",
        ),
    ],
)

print("[kimi-kda-fused] ALL KDA fused decode (H=24 FP32+BF16 TMA+PDL) & verify patches applied cleanly!")
