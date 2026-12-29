#pragma once

#include <dpo/builder.hpp>

#include <iosfwd>

namespace dpo {

// Use separate binary streams for byte-identical LF output on every platform.
void write_jsonl(std::span<const Pair> pairs, std::ostream& train, std::ostream& validation);

} // namespace dpo
