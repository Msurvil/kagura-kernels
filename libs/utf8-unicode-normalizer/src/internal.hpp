// SPDX-License-Identifier: MIT
#pragma once

#include "utf8_unicode_normalizer.hpp"

namespace utf8::detail {

ValidationResult validate_scalar(std::string_view text) noexcept;
ValidationResult validate_avx2(std::string_view text) noexcept;

} // namespace utf8::detail
