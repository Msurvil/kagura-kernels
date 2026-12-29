// SPDX-License-Identifier: MIT
#pragma once

#include <smocc/solver.hpp>

#include <iosfwd>
#include <span>

namespace smocc {

enum class Format { json, csv };

struct Row {
    std::string_view function;
    Kernel kernel;
    Device device{preset(Arch::sm_86)};
};

struct Summary {
    bool invalid{};
    bool spill_violation{};
};

// Solve each row once. Input names should be UTF-8. Check the stream for I/O errors.
Summary write_table(std::ostream& out, std::span<const Row> rows, Format format);

} // namespace smocc
