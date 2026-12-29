#pragma once

#include <retention_guard/guard.hpp>

namespace retention_guard {

// A report may contain one candidate or an entire sweep.
[[nodiscard]] std::string audit_json(std::span<const Evaluation> evaluations, Bounds bounds);
[[nodiscard]] std::string audit_markdown(std::span<const Evaluation> evaluations, Bounds bounds);

// Includes the applied decision even when a candidate qualifies before convergence.
[[nodiscard]] std::string audit_json(const SearchResult& result);
[[nodiscard]] std::string audit_markdown(const SearchResult& result);

}  // namespace retention_guard
