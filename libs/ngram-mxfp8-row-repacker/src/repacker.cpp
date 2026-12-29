#include "detail.hpp"
#include "pipeline.hpp"

#include <array>
#include <cstring>

namespace mxr {
namespace fs = std::filesystem;
namespace {
using detail::Requests;
using detail::Stripe;

std::uint64_t available(Region region, std::uint32_t width) {
    const auto bytes = region.source.size();
    if (region.offset > bytes) throw std::out_of_range("input region starts past EOF");
    return (bytes - region.offset) / width;
}

std::uint64_t position(const Header& h, const Stripe& stripe) {
    return h.payload_offset + stripe.row * h.row_stride_bytes;
}

void interleave(const Header& h, Stripe s, detail::Copy copy) {
    const auto d = h.shape.row_dim;
    const auto g = h.scales_per_row();
    const auto stride = static_cast<std::size_t>(h.row_stride_bytes);
    for (std::size_t i = 0; i < s.count; ++i) {
        auto* row = s.packed.data() + i * stride;
        copy(row, s.codes.data() + i * d, d);
        std::memcpy(row + d, s.scales.data() + i * g, g);
        std::memset(row + d + g, 0, stride - d - g);
    }
}

void separate(const Header& h, Stripe s) {
    const auto d = h.shape.row_dim;
    const auto g = h.scales_per_row();
    for (std::size_t i = 0; i < s.count; ++i) {
        const auto* row = s.packed.data() + i * static_cast<std::size_t>(h.row_stride_bytes);
        std::memcpy(s.codes.data() + i * d, row, d);
        std::memcpy(s.scales.data() + i * g, row + d, g);
    }
}

void compare_prefix(const Source& prior, const Header& h, Stripe s) {
    prior.read_at(position(h, s), s.packed);
    detail::check_padding(s.packed, h);
    const auto d = h.shape.row_dim;
    const auto g = h.scales_per_row();
    for (std::size_t i = 0; i < s.count; ++i) {
        const auto* row = s.packed.data() + i * static_cast<std::size_t>(h.row_stride_bytes);
        if (std::memcmp(row, s.codes.data() + i * d, d) != 0 ||
            std::memcmp(row + d, s.scales.data() + i * g, g) != 0)
            throw std::runtime_error("saved rows differ from source regions");
    }
}

// Partial files carry an invalid MXR1 magic until the payload is complete.
// Only whole rows are candidates for reuse, including after a short write.
std::uint64_t start(Sink& output, const Source* prior, const Header& h) {
    auto marker = h.encode();
    marker[2] = std::byte{'P'};
    const auto length = prior ? prior->size() : 0;
    if (length != 0) {
        if (length < header_bytes || length > h.file_size())
            throw std::runtime_error("invalid resume file length");
        HeaderBytes stored;
        prior->read_at(0, stored);
        if (stored != marker) {
            // A previous run may have finished the header but failed to rename.
            auto finished = Header::decode(stored);
            finished.payload_crc32c = 0;
            if (length != h.file_size() || finished.encode() != h.encode())
                throw std::runtime_error("incompatible resume file");
        }
        if (length >= h.payload_offset) {
            detail::check_gap(*prior, h);
            return std::min(h.shape.num_rows, (length - h.payload_offset) / h.row_stride_bytes);
        }
    }
    output.resize(0);
    output.write_at(0, marker);
    if (h.payload_offset != header_bytes) {
        constexpr std::array<std::byte, 4096 - header_bytes> zeros{};
        output.write_at(header_bytes, zeros);
    }
    return 0;
}

} // namespace

struct RowRepacker::Impl {
    std::size_t size;
    std::unique_ptr<std::byte[]> storage;
    detail::Prefetch worker;

    explicit Impl(std::size_t bytes)
        : size(bytes), storage(std::make_unique_for_overwrite<std::byte[]>(bytes)) {}

    PackResult pack(Region codes, Region scales, Sink& output, Shape shape,
                    PackOptions options, const Source* prior) {
        auto h = Header::make(shape, options.alignment, options.metadata.size());
        detail::Pipeline pipeline({storage.get(), size}, h, worker);
        const auto ready = std::min({shape.num_rows, available(codes, shape.row_dim),
                                     available(scales, h.scales_per_row())});
        if (!prior && ready != shape.num_rows)
            throw std::runtime_error("truncated source region");
        const auto saved = start(output, prior, h);
        if (ready < saved) throw std::runtime_error("source shorter than saved prefix");

        const auto load = [&](Stripe s) {
            return Requests{{&codes.source, codes.offset + s.row * shape.row_dim, s.codes},
                            {&scales.source, scales.offset + s.row * h.scales_per_row(), s.scales}};
        };
        pipeline.run(0, saved, load, [&](Stripe s) {
            compare_prefix(*prior, h, s);
            h.payload_crc32c = crc32c(s.packed, h.payload_crc32c);
        });
        const auto copy = detail::select_copy(options.allow_avx2);
        pipeline.run(saved, ready, load, [&](Stripe s) {
            interleave(h, s, copy);
            h.payload_crc32c = crc32c(s.packed, h.payload_crc32c);
            output.write_at(position(h, s), s.packed);
        });
        if (ready != shape.num_rows)
            throw std::runtime_error("truncated source region, saved complete rows");
        if (!options.metadata.empty()) output.write_at(h.metadata_offset, options.metadata);
        output.resize(h.file_size());
        output.write_at(0, h.encode());
        return {h, saved};
    }
};

RowRepacker::RowRepacker(std::size_t workspace) {
    if (workspace == 0 || workspace > max_workspace)
        throw std::invalid_argument("workspace must be between 1 byte and 16 MiB");
    impl_ = std::make_unique<Impl>(workspace);
}

RowRepacker::~RowRepacker() = default;
std::size_t RowRepacker::workspace_bytes() const noexcept { return impl_->size; }

Header RowRepacker::pack(Region codes, Region scales, Sink& output,
                         Shape shape, PackOptions options) {
    return impl_->pack(codes, scales, output, shape, options, nullptr).header;
}

Header RowRepacker::unpack(const Source& input, Sink& codes, Sink& scales) {
    if (&codes == &scales) throw std::invalid_argument("split sinks must differ");
    const RowReader reader(input);
    const auto& h = reader.header();
    detail::Pipeline pipeline({impl_->storage.get(), impl_->size}, h, impl_->worker);
    detail::check_gap(input, h);
    std::uint32_t crc = 0;
    pipeline.run(0, h.shape.num_rows, [&](Stripe s) {
        return Requests{{&input, position(h, s), s.packed}};
    }, [&](Stripe s) {
        detail::check_padding(s.packed, h);
        crc = crc32c(s.packed, crc);
        separate(h, s);
        codes.write_at(s.row * h.shape.row_dim, s.codes);
        scales.write_at(s.row * h.scales_per_row(), s.scales);
    });
    detail::check_crc(crc, h);
    codes.resize(h.shape.num_rows * h.shape.row_dim);
    scales.resize(h.shape.num_rows * h.scales_per_row());
    return h;
}

PackResult RowRepacker::pack_files(const FileRegion& codes, const FileRegion& scales,
                                   const fs::path& destination, Shape shape,
                                   PackOptions options, PackMode mode) {
    const FileSource c(codes.path);
    const FileSource s(scales.path);
    const bool resume = mode == PackMode::resumable;
    detail::check_paths(codes.path, destination);
    detail::check_paths(scales.path, destination);
    if (resume) {
        auto part = destination;
        part += ".part";
        detail::check_paths(codes.path, part);
        detail::check_paths(scales.path, part);
    }
    detail::StagedFile output(destination, resume);
    auto result = impl_->pack({c, codes.offset}, {s, scales.offset}, output, shape,
                              options, resume ? &output : nullptr);
    output.prepare();
    output.publish();
    return result;
}

Header RowRepacker::unpack_files(const fs::path& input, const fs::path& codes,
                                 const fs::path& scales) {
    detail::check_paths(input, codes);
    detail::check_paths(input, scales);
    detail::check_paths(codes, scales);
    const FileSource source(input);
    detail::StagedFile c(codes);
    detail::StagedFile s(scales);
    auto result = unpack(source, c, s);
    c.prepare();
    s.prepare();
    c.publish();
    s.publish();
    return result;
}

} // namespace mxr
