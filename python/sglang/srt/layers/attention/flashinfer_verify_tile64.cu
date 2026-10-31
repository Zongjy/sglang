/*
 * Planner bindings adapted from FlashInfer batch_prefill.cu.
 * Copyright (c) 2023 by FlashInfer team.
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *     http://www.apache.org/licenses/LICENSE-2.0
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

// Load the normal helper definition first, then specialize only this planner
// translation unit. All tile counts and workspace sizes are computed with 64;
// rewriting plan_info.cta_tile_q AFTER planning would be incorrect.
#include <flashinfer/utils.cuh>
#define FA2DetermineCtaTileQ(...) 64U
#include <flashinfer/attention/scheduler.cuh>
#undef FA2DetermineCtaTileQ

#include "tvm/ffi/container/array.h"
#include "tvm_ffi_utils.h"

using namespace flashinfer;
using tvm::ffi::Array;

void CheckVerifyLayout(TensorView qo_indptr, TensorView kv_indptr,
                       int64_t head_dim_qk, int64_t head_dim_vo) {
  TVM_FFI_ICHECK(head_dim_qk == 128 && head_dim_vo == 128)
      << "PSD tile64 planner requires head_dim=128";
  TVM_FFI_ICHECK(qo_indptr.dtype().code == kDLInt && qo_indptr.dtype().bits == 32 &&
                kv_indptr.dtype().code == kDLInt && kv_indptr.dtype().bits == 32)
      << "PSD tile64 planner requires int32 indices";
}

Array<int64_t> Plan(
    TensorView float_workspace_buffer, TensorView int_workspace_buffer,
    TensorView page_locked_int_workspace_buffer, TensorView qo_indptr, TensorView kv_indptr,
    TensorView kv_len_arr, int64_t total_num_rows, int64_t batch_size, int64_t num_qo_heads,
    int64_t num_kv_heads, int64_t page_size, bool enable_cuda_graph, int64_t head_dim_qk,
    int64_t head_dim_vo, bool causal, int64_t window_left, int64_t fixed_split_size,
    bool disable_split_kv, int64_t num_colocated_ctas, int64_t uniform_q_len) {
  CheckVerifyLayout(qo_indptr, kv_indptr, head_dim_qk, head_dim_vo);
  PrefillPlanInfo info;
  ffi::CUDADeviceGuard guard(float_workspace_buffer.device().device_id);
  auto stream = get_stream(float_workspace_buffer.device());
  auto status = PrefillPlan<int32_t>(
      float_workspace_buffer.data_ptr(),
      float_workspace_buffer.size(0) * get_element_size(float_workspace_buffer),
      int_workspace_buffer.data_ptr(), page_locked_int_workspace_buffer.data_ptr(),
      int_workspace_buffer.size(0) * get_element_size(int_workspace_buffer), info,
      static_cast<int32_t*>(qo_indptr.data_ptr()), static_cast<int32_t*>(kv_indptr.data_ptr()),
      total_num_rows, batch_size, num_qo_heads, num_kv_heads, head_dim_qk, head_dim_vo,
      page_size, enable_cuda_graph, 2, window_left, fixed_split_size, disable_split_kv,
      num_colocated_ctas, uniform_q_len, stream, 2);
  TVM_FFI_ICHECK(status == cudaSuccess) << cudaGetErrorString(status);
  TVM_FFI_ICHECK(info.cta_tile_q == 64);
  return Array(info.ToVector());
}

Array<int64_t> WorkspaceSize(
    TensorView device_buffer, TensorView qo_indptr, TensorView kv_indptr, TensorView kv_len_arr,
    int64_t total_num_rows, int64_t batch_size, int64_t num_qo_heads, int64_t num_kv_heads,
    int64_t page_size, bool enable_cuda_graph, int64_t head_dim_qk, int64_t head_dim_vo,
    bool causal, int64_t window_left, int64_t fixed_split_size, bool disable_split_kv,
    int64_t num_colocated_ctas, int64_t uniform_q_len) {
  CheckVerifyLayout(qo_indptr, kv_indptr, head_dim_qk, head_dim_vo);
  size_t float_bytes = 0, int_bytes = 0;
  ffi::CUDADeviceGuard guard(device_buffer.device().device_id);
  auto status = PrefillPlanWorkspaceSize<int32_t>(
      float_bytes, int_bytes, static_cast<int32_t*>(qo_indptr.data_ptr()),
      static_cast<int32_t*>(kv_indptr.data_ptr()), total_num_rows, batch_size, num_qo_heads,
      num_kv_heads, head_dim_qk, head_dim_vo, page_size, enable_cuda_graph, 2, window_left,
      fixed_split_size, disable_split_kv, num_colocated_ctas, uniform_q_len,
      get_stream(device_buffer.device()), 2);
  TVM_FFI_ICHECK(status == cudaSuccess) << cudaGetErrorString(status);
  return Array<int64_t>({static_cast<int64_t>(float_bytes), static_cast<int64_t>(int_bytes)});
}

TVM_FFI_DLL_EXPORT_TYPED_FUNC(plan, Plan);
TVM_FFI_DLL_EXPORT_TYPED_FUNC(workspace_size, WorkspaceSize);
