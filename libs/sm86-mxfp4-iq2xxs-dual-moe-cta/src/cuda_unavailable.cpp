// Copyright (c) 2026 Open Source Contributors
// SPDX-License-Identifier: MIT
#include "sm86_mxfp4_iq2xxs_dual_moe_cta.hpp"

namespace sm86_moe {

bool cuda_compiled() noexcept { return false; }

Status moe_gemv_cuda(const MoeProblem&, StreamHandle) noexcept {
    return Status::cuda_unavailable;
}

}  // namespace sm86_moe
