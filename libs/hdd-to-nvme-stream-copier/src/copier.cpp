#include "streamcopy/copier.hpp"
#include "checkpoint.hpp"
#include "pipeline.hpp"

#include <memory>
#include <stdexcept>

namespace streamcopy {
namespace {
using namespace detail;

bool present(const fs::path& path, const fs::path& source) {
    const auto status = fs::symlink_status(path);
    if (!fs::exists(status)) return false;
    if (!fs::is_regular_file(status) || fs::equivalent(path, source))
        throw std::invalid_argument("invalid destination or staging path");
    return true;
}

void check_source(const File& input, Identity original) {
    if (input.identity() != original) throw std::runtime_error("source changed during copy");
}

void check_digest(const Options& options, const Digest& digest) {
    if (options.expected_sha256 && *options.expected_sha256 != digest)
        throw std::runtime_error("expected SHA-256 mismatch");
}

class FileTransfer final : public Transfer {
public:
    FileTransfer(File& input, File& output, Checkpoints& manifest,
                 const Options& options, Identity source)
        : input_(input), output_(output), manifest_(manifest), options_(options), source_(source) {}

    std::size_t read(std::span<std::byte> out) override { return input_.read(out); }
    std::size_t write(std::span<const std::byte> in) override { return output_.write(in); }

    bool checkpoint(std::uint64_t offset, const Digest& prefix) override {
        check_source(input_, source_);
        output_.sync();
        const auto staged = output_.identity();
        if (staged.size != offset) throw std::runtime_error("incorrect staged size");
        manifest_.save(offset, prefix);
        const bool proceed = !options_.progress ||
                             options_.progress(offset, source_.size, options_.context);
        if (output_.identity() != staged)
            throw std::runtime_error("staged file changed during checkpoint");
        return proceed;
    }

private:
    File& input_;
    File& output_;
    Checkpoints& manifest_;
    const Options& options_;
    Identity source_;
};

void remove_manifest(const Paths& paths) {
    fs::remove(paths.manifest);
    sync_directory(paths.directory);
}
} // namespace

StreamCopier::StreamCopier(Options options) : options_(options) {
    validate(options_);
}

Result StreamCopier::copy(const fs::path& source, const fs::path& destination) const {
    if (source.empty() || !destination.has_filename())
        throw std::invalid_argument("missing file path");
    File input(source, Mode::read);
    const auto origin = input.identity();
    if (origin.size > Sha256::max_bytes) throw std::length_error("source too large");

    const Paths paths(destination);
    const bool installed = present(destination, source);
    const bool staged = present(paths.part, source);
    const bool saved = present(paths.manifest, source);
    const bool temporary = present(paths.temporary, source);
    Pool pool(options_);
    Checkpoints checkpoints(paths, origin, options_.checkpoint_bytes);

    if (saved && !staged) {
        // A crash after the rename can leave just the final manifest.
        if (!installed) throw std::runtime_error("missing staged file");
        File final(destination, Mode::read);
        const auto hash = checkpoints.restore(final, pool.buffer(0), true);
        const auto digest = hash.digest();
        check_source(input, origin);
        check_digest(options_, digest);
        remove_manifest(paths);
        return {origin.size, origin.size, digest, true};
    }
    if (temporary && !staged) throw std::runtime_error("unexpected checkpoint temporary file");

    File output(paths.part, staged ? Mode::resume : Mode::create);
    Sha256 prefix;
    if (saved) {
        prefix = checkpoints.restore(output, pool.buffer(0), false);
        // An interrupted write may extend past the last successful commit.
        output.truncate(prefix.size());
        input.seek(prefix.size());
    } else if (output.identity().size != 0) {
        throw std::runtime_error("staged data without checkpoint");
    }
    if (temporary) fs::remove(paths.temporary);
    if (!saved) {
        output.sync();
        checkpoints.save(0, prefix.digest());
    }

    FileTransfer transfer(input, output, checkpoints, options_, origin);
    const auto result = pump(transfer, pool, origin.size, options_.checkpoint_bytes, prefix);
    if (result.paused) return {result.offset, prefix.size(), result.digest, false};

    check_source(input, origin);
    check_digest(options_, result.digest);
    if (output.identity().size != origin.size) throw std::runtime_error("staged size changed");
    if (prefix.size() == origin.size && saved) output.sync();
    output.close();
    replace(paths.part, destination, paths.directory);
    remove_manifest(paths);
    return {origin.size, prefix.size(), result.digest, true};
}

Digest hash_file(const fs::path& path) {
    File input(path, Mode::read);
    const auto origin = input.identity();
    if (origin.size > Sha256::max_bytes) throw std::length_error("file too large");
    constexpr std::size_t chunk_size = 512 * 1024;
    auto scratch = std::make_unique_for_overwrite<std::byte[]>(chunk_size);
    Sha256 hash;
    hash_bytes(input, hash, origin.size, {scratch.get(), chunk_size});
    check_source(input, origin);
    return hash.digest();
}

} // namespace streamcopy
