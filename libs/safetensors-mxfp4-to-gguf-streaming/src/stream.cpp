#include "internal.hpp"

#include <algorithm>

namespace mxpack::detail {
namespace {

constexpr std::size_t prefix_size = 20, record_size = 12;

auto journal_prefix(const Plan& plan, const Header& header) {
    std::array<std::byte, prefix_size> b{};
    auto magic = as_view("MXJRNL01");
    std::copy(magic.begin(), magic.end(), b.begin());
    encode(b.data() + 8, plan.fingerprint);
    encode(b.data() + 12, crc32c(header.bytes));
    encode(b.data() + 16, crc32c(View(b).first(16)));
    return b;
}

void recover(const fs::path& log, const fs::path& partial, const Plan& plan,
             const Header& header, std::vector<u32>& crcs, std::size_t scratch_size) {
    require(!fs::is_symlink(log) && !fs::is_symlink(partial), "unexpected checkpoint symlink");
    const auto size = file_bytes(log);
    require(size >= prefix_size, "truncated checkpoint header");
    const auto records = (size - prefix_size) / record_size;
    require(records <= plan.entries.size(), "too many journal entries");
    auto partial_size = file_bytes(partial);
    const auto& last = plan.entries.back();
    require(partial_size <= add(plan.data_start, add(last.offset, aligned(last.size()))),
            "oversized partial output");

    std::ifstream journal(log, std::ios::binary);
    std::ifstream data(partial, std::ios::binary);
    std::array<std::byte, prefix_size> prefix;
    read_all(journal, prefix);
    require(prefix == journal_prefix(plan, header), "journal corrupt or inputs/plan changed");
    std::vector<std::byte> scratch(scratch_size);
    if (records) seek_read(data, plan.data_start);
    for (std::size_t i = 0; i < records; ++i) {
        std::array<std::byte, record_size> b;
        read_all(journal, b);
        require(decode<u32>(b.data()) == i &&
                crc32c(View(b).first(8)) == decode<u32>(b.data() + 8), "invalid journal record");
        auto crc = decode<u32>(b.data() + 4);
        check_payload(data, plan.entries[i].size(), crc, scratch);
        crcs.push_back(crc);
    }
    journal.close();
    data.close();
    // A short final append cannot commit an entry. Full invalid records are errors.
    const auto committed = prefix_size + records * record_size;
    if (committed != size) fs::resize_file(log, committed);
}

bool occupied(const fs::path& path) {
    return fs::symlink_status(path).type() != fs::file_type::not_found;
}

Stats run(const Options& options) {
    require(!options.output.empty(), "missing output path");
    require(options.num_threads >= 1 && options.num_threads <= 32, "threads must be in [1,32]");
    require(options.buffer_bytes >= 8192 && options.buffer_bytes <= (256u << 20),
            "buffer pool must be between 8 KiB and 256 MiB");
    auto partial = options.output;
    auto log = options.output;
    partial += ".partial";
    log += ".journal";
    require(!occupied(options.output), "output already exists");
    if (!options.resume)
        require(!occupied(log) && !occupied(partial), "checkpoint exists, use --resume");
    Plan plan = plan_inputs(options);
    auto header = make_header(plan);
    check_inputs(plan);
    Stats stats;
    stats.entries = plan.entries.size();
    std::vector<u32> crcs;
    crcs.reserve(stats.entries);
    const auto scratch_size = std::min(verify_buffer, options.buffer_bytes);
    if (options.resume) recover(log, partial, plan, header, crcs, scratch_size);
    stats.resumed = crcs.size();

    // Reserve the header via a seek. It is rebuilt from the plan and journal
    // on finalization, even if the previous process died while writing it.
    auto mode = std::ios::binary | std::ios::out;
    std::fstream data(partial, mode | (options.resume ? std::ios::in : std::ios::trunc));
    require(bool(data), "could not open partial output");
    std::ofstream journal(log, mode | (options.resume ? std::ios::app : std::ios::trunc));
    require(bool(journal), "could not open journal");
    if (!options.resume) {
        write_all(journal, journal_prefix(plan, header));
        flush(journal);
    }
    stream_entries(plan, options, stats, data, journal, crcs);
    journal.close();
    require(bool(journal), "journal close failed");
    if (crcs.size() != stats.entries) return stats;
    check_inputs(plan);
    header.finish(crcs);
    seek_write(data, 0);
    write_all(data, header.bytes);
    data.close();
    require(bool(data), "output close failed");
    require(verify_gguf(partial, scratch_size) == stats.entries, "GGUF read-back failed");
    require(!occupied(options.output), "output appeared during repack");
    fs::rename(partial, options.output);
    fs::remove(log);
    stats.complete = true;
    return stats;
}

} // namespace

void checkpoint(std::ostream& journal, std::size_t index, u32 crc) {
    std::array<std::byte, record_size> b;
    encode(b.data(), static_cast<u32>(index));
    encode(b.data() + 4, crc);
    encode(b.data() + 8, crc32c(View(b).first(8)));
    write_all(journal, b);
    flush(journal);
}

} // namespace mxpack::detail

namespace mxpack {
Stats repack(const Options& options) { return detail::run(options); }
} // namespace mxpack
