// SPDX-License-Identifier: MIT
#pragma once

#include <smocc/solver.hpp>

#include <cstddef>
#include <optional>
#include <string_view>

namespace smocc {

struct Entry {
    std::string_view function; // borrowed from the input log
    std::optional<Arch> arch;  // absent in headerless reports
    Kernel kernel;            // set launch size and workload before solving
};

enum class ParseCode { entry, end, empty, malformed, missing_registers, unsupported_arch, assembly_error };
std::string_view name(ParseCode code) noexcept;

// Input must outlive the parser and every borrowed function name. No copies,
// allocation or regex engine. Consume to 'end' to validate the entire log.
class PtxasParser {
public:
    explicit PtxasParser(std::string_view log) noexcept : rest_(log) {}
    [[nodiscard]] ParseCode next(Entry& entry) noexcept;
    [[nodiscard]] std::size_t line() const noexcept { return line_; }
private:
    std::string_view rest_;
    std::size_t line_{};
    bool produced_{};
};

} // namespace smocc
