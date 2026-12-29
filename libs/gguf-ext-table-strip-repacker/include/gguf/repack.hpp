#pragma once

#include "gguf/format.hpp"

#include <memory>
#include <string>
#include <vector>

namespace gguf {

class StripFilter {
public:
    void add_exact(std::string_view name);
    void add_prefix(std::string_view prefix);
    void add_glob(std::string_view pattern);
    bool matches(std::string_view name) const noexcept;

private:
    enum class Kind { exact, prefix, glob };
    struct Rule { Kind kind; std::string pattern; };
    std::vector<Rule> rules_;
};

struct Report {
    std::uint64_t kept_tensors;
    std::uint64_t stripped_tensors;
    std::uint64_t bytes_before;
    std::uint64_t bytes_after;
    double saved_ratio;
    std::uint64_t sidecar_bytes; // projected size if requested
};

struct Options {
    std::uint32_t alignment = 0; // zero inherits the input alignment
};

Report dry_run(const Input& input, const StripFilter& filter, Options options = {});

// Construct once and reuse the transfer buffer across files and verification passes.
class Repacker {
public:
    static constexpr std::size_t buffer_size = 4 * 1024 * 1024;
    Repacker();
    Report repack(const Input& input, Output& kept, const StripFilter& filter,
                  Options options = {}, Output* sidecar = nullptr);
    void verify(const Input& input, const Input& kept, const StripFilter& filter,
                Options options = {}, const Input* sidecar = nullptr);

private:
    std::unique_ptr<std::byte[]> buffer_;
};

} // namespace gguf
