#include "internal.hpp"
#include <algorithm>
#include <memory>
#include <optional>

namespace stgguf::detail {
namespace {
struct Paths {
    fs::path output, part, ledger, ledger_part, checkpoint, initial;

    explicit Paths(const fs::path& out)
        : output(out), part(fs::path(out) += ".part"), ledger(fs::path(out) += ".ndjson"),
          ledger_part(fs::path(ledger) += ".part"), checkpoint(fs::path(out) += ".convert.ckpt"),
          initial(fs::path(checkpoint) += ".tmp") {}

    void validate(std::span<const fs::path> inputs) const {
        auto check = [](const fs::path& p) {
            if (p.empty() || p.native().find(fs::path::value_type{}) != fs::path::string_type::npos)
                throw std::invalid_argument("invalid file path");
        };
        for (const auto& p : inputs) check(p);
        for (const auto* path : {&output, &part, &ledger, &ledger_part, &checkpoint, &initial}) {
            check(*path);
            auto status = fs::symlink_status(*path);
            if (!fs::exists(status)) continue;
            if (!fs::is_regular_file(status) || fs::hard_link_count(*path) != 1)
                throw std::invalid_argument("unsafe output or sidecar path");
            for (const auto& input : inputs)
                if (fs::equivalent(input, *path)) throw std::invalid_argument("input aliases output");
        }
    }
};

constexpr std::string_view magic = "STCKPT01";
constexpr std::size_t header_size = magic.size() + Digest{}.size();
constexpr std::size_t record_size = 3 * Digest{}.size();

Digest link(const Digest& previous, const Hashes& pair) {
    Sha256 hash;
    hash.update(previous);
    hash.update(pair.source);
    hash.update(pair.output);
    return hash.digest();
}

void create_checkpoint(const Paths& paths, const Digest& id) {
    File initial(paths.initial, Mode::create);
    initial.write(bytes(magic));
    initial.write(id);
    initial.sync();
    initial.close();
    publish(paths.initial, paths.checkpoint);
}

class Journal {
    File file;
    Digest chain;
    std::size_t records = 0;
public:
    Journal(const Paths& paths, const Digest& id, std::size_t limit)
        : file(paths.checkpoint, Mode::update), chain(id) {
        std::array<Byte, magic.size()> prefix;
        Digest stored;
        file.read(prefix);
        file.read(stored);
        if (!std::equal(prefix.begin(), prefix.end(), magic.begin()) || stored != id)
            throw std::runtime_error("checkpoint does not match inputs or options");
        const auto n = fs::file_size(paths.checkpoint);
        if (n < header_size || n - header_size > record_size * limit)
            throw std::runtime_error("invalid checkpoint size");
        records = static_cast<std::size_t>((n - header_size) / record_size);
    }

    std::size_t count() const { return records; }

    Hashes replay() {
        Hashes pair;
        Digest stored;
        file.read(pair.source);
        file.read(pair.output);
        file.read(stored);
        chain = link(chain, pair);
        if (chain != stored) throw std::runtime_error("damaged checkpoint record");
        return pair;
    }

    void prepare_append() {
        // A partial final record was never committed. Discard it with the data tail.
        file.truncate(header_size + records * record_size);
    }

    void commit(const Hashes& pair) {
        chain = link(chain, pair);
        file.write(pair.source);
        file.write(pair.output);
        file.write(chain);
        file.sync();
    }

    void close() { file.close(); }
};

std::size_t padding(const Tensor& t) {
    return static_cast<std::size_t>(aligned(t.output_size()) - t.output_size());
}

void verify(Workspace& work, File& output, const Tensor& t, const Digest& expected) {
    Sha256 hash;
    auto remaining = t.output_size();
    while (remaining) {
        auto n = std::min<std::uint64_t>(remaining, work.arena.size());
        auto chunk = Bytes(work.arena).first(static_cast<std::size_t>(n));
        output.read(chunk);
        hash.update(chunk);
        remaining -= n;
    }
    auto pad = Bytes(work.arena).first(padding(t));
    output.read(pad);
    if (hash.digest() != expected || std::any_of(pad.begin(), pad.end(), [](Byte b) { return b != 0; }))
        throw std::runtime_error("damaged checkpointed GGUF payload");
}

Hashes stream(Workspace& work, File& input, File& output, const Tensor& t, Target target) {
    const bool transform = t.source != t.output;
    auto arena = Bytes(work.arena);
    const auto capacity = transform ? arena.size() / 2 : arena.size();
    auto dest = arena.subspan(capacity);
    Sha256 source, converted;
    auto remaining = t.source_size();
    std::uint64_t written = 0;
    while (remaining) {
        const auto n = std::min<std::uint64_t>(remaining, capacity);
        auto chunk = arena.first(static_cast<std::size_t>(n));
        input.read(chunk);
        source.update(chunk);
        View payload = chunk;
        if (transform) {
            payload = dest.first(convert_chunk(t.source, target, chunk, dest));
            converted.update(payload);
        }
        output.write(payload);
        remaining -= n;
        written += payload.size();
    }
    if (written != t.output_size()) throw std::logic_error("unexpected conversion size");
    constexpr std::array<Byte, alignment> zeros{};
    output.write(View(zeros).first(padding(t)));
    output.sync(); // Journal records must never precede durable payloads.
    auto original = source.digest();
    return {original, transform ? converted.digest() : original};
}

Result run(Workspace& work, std::span<const fs::path> inputs, const Paths& paths, Options options) {
    paths.validate(inputs);
    const auto id = plan(work, inputs, options.target);
    const bool resume = fs::exists(paths.checkpoint);
    // The process may have stopped between publication of the GGUF and its ledger.
    const bool published = resume && !fs::exists(paths.part);
    File output(published ? paths.output : paths.part,
                published ? Mode::read : resume ? Mode::update : Mode::create);
    const auto base = gguf_header(work, output, resume);
    const auto end = add(base, work.payload_end);
    if (!resume) {
        output.sync();
        create_checkpoint(paths, id);
    }
    Journal journal(paths, id, work.count);
    if (published && (journal.count() != work.count || fs::file_size(paths.output) != end))
        throw std::runtime_error("missing staged GGUF");
    File ledger(paths.ledger_part, Mode::create);
    Result result{false, sizeof(work), journal.count()};
    auto tensors = work.list();
    for (const auto& t : tensors.first(journal.count())) {
        auto hashes = journal.replay();
        verify(work, output, t, hashes.output);
        ledger_row(work, ledger, t, base, hashes);
    }
    if (resume && !published) {
        const auto next = journal.count() == work.count ? end : base + tensors[journal.count()].output_offset;
        output.truncate(next);
    }
    if (!published) journal.prepare_append();

    if (!published && result.resumed_tensors >= options.stop_after) return result;
    std::optional<File> input;
    std::size_t current = inputs.size();
    for (const auto& t : tensors.subspan(journal.count())) {
        if (current != t.shard) {
            current = t.shard;
            if (work.stamps[current] != stamp(inputs[current])) throw std::runtime_error("source changed");
            input.emplace(inputs[current], Mode::read);
            input->seek(t.input_offset);
        }
        const auto hashes = stream(work, *input, output, t, options.target);
        journal.commit(hashes);
        ledger_row(work, ledger, t, base, hashes);
        ++result.written_tensors;
        result.source_bytes += t.source_size();
        result.output_bytes += t.output_size();
        if (result.resumed_tensors + result.written_tensors >= options.stop_after) return result;
    }
    for (std::size_t i = 0; i < inputs.size(); ++i)
        if (work.stamps[i] != stamp(inputs[i])) throw std::runtime_error("source changed during conversion");

    ledger.sync();
    ledger.close();
    journal.close();
    if (!published) output.sync();
    output.close();
    if (!published) publish(paths.part, paths.output);
    publish(paths.ledger_part, paths.ledger);
    fs::remove(paths.checkpoint);
    sync_parent(paths.output);
    result.complete = true;
    return result;
}
} // namespace
} // namespace stgguf::detail

namespace stgguf {
Result convert(std::span<const std::filesystem::path> shards, const std::filesystem::path& output,
               Options options) {
    if (shards.empty() || shards.size() > max_shards) throw std::invalid_argument("invalid shard count");
    if (options.target > Target::q8_0) throw std::invalid_argument("unknown target");
    if (output.native().size() > 32767) throw std::length_error("output path too long");
    std::unique_ptr<detail::Workspace> work(new detail::Workspace);
    return detail::run(*work, shards, detail::Paths(output), options);
}
} // namespace stgguf
