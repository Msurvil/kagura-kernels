#pragma once

#include <mxfp4/codec.hpp>
#include <mxfp4/safetensors.hpp>

namespace mxfp4 {

struct Options {
    bool align_rows = false;
    bool manifest = false;
    Backend backend = Backend::automatic;
    HeaderLimits limits{};
};

struct Entry {
    std::string name;
    std::vector<std::uint64_t> shape;  // Logical weights, including unpacked width.
    bool packed_input;
    std::uint64_t weight_offset;       // Absolute input offsets.
    std::uint64_t scale_offset;
    std::uint64_t rows;
    std::uint64_t blocks_per_row;
    std::uint64_t row_stride;
    std::uint64_t offset;              // Relative to output data_start().
};

class Mxfp4Repacker {
public:
    // Source must remain alive and unchanged through repack and verify.
    explicit Mxfp4Repacker(Reader& source, Options options = {});
    std::span<const Entry> entries() const noexcept { return entries_; }
    std::uint64_t data_start() const noexcept { return manifest_.size(); }
    std::uint64_t output_size() const noexcept { return size_; }
    Backend backend() const noexcept { return codec_.backend(); }

    void repack(Writer& destination) const;
    void verify(Reader& output) const;

private:
    void transfer(Writer* destination, Reader* output) const;

    Reader& source_;
    Codec codec_;
    std::vector<Entry> entries_;
    std::string manifest_;
    std::uint64_t size_ = 0;
};

} // namespace mxfp4
