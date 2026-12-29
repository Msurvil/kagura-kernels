#pragma once

#include <train_trace/verifier.hpp>

namespace train_trace::detail {

struct ArgumentCheck {
    Code code = Code::count;
    std::size_t byte = no_position;
};

ArgumentCheck check_arguments(std::string_view json, const ToolSchema* schema) noexcept;

} // namespace train_trace::detail
