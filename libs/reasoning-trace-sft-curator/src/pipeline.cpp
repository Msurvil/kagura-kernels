// SPDX-License-Identifier: MIT
#include "internal.hpp"

#include <algorithm>
#include <bit>
#include <charconv>
#include <cmath>
#include <fstream>
#include <map>
#include <numeric>
#include <stdexcept>
#include <tuple>

namespace trace_curator {

std::vector<Bin> pack_ffd(std::span<const std::uint32_t> sizes, std::uint32_t capacity) {
    if (!capacity) throw std::invalid_argument("zero context length");
    std::vector<std::size_t> order(sizes.size());
    std::iota(order.begin(), order.end(), std::size_t{0});
    std::stable_sort(order.begin(), order.end(), [&](auto a, auto b) { return sizes[a] > sizes[b]; });

    // A node stores the largest free space in its range. Descending left
    // whenever possible finds exactly the first fitting bin in O(log n).
    const auto leaves = std::bit_ceil(sizes.size());
    std::vector<std::uint32_t> space(2*leaves, capacity);
    std::vector<Bin> bins;
    for (auto i : order) {
        const auto size = sizes[i];
        if (!size || size > capacity) throw std::invalid_argument("item outside token budget");
        std::size_t node = 1;
        while (node < leaves) {
            node *= 2;
            if (space[node] < size) ++node;
        }
        const auto b = node-leaves;
        if (b == bins.size()) bins.emplace_back();
        bins[b].indices.push_back(i);
        bins[b].tokens += size;
        space[node] -= size;
        while ((node /= 2) != 0) space[node] = std::max(space[2*node], space[2*node+1]);
    }
    return bins;
}

namespace {
namespace fs = std::filesystem;
using U64 = std::uint64_t;
constexpr const char* files[] = {
    "train.jsonl", "val.jsonl", "quarantine.jsonl", "oversize.jsonl", "malformed.jsonl"
};

struct Workspace {
    fs::path root, stage;
    explicit Workspace(const fs::path& output) : root(output), stage(root/".curator-work") {
        fs::create_directories(root);
        for (auto name : files) {
            if (fs::exists(root/name)) throw std::runtime_error("result file already exists");
        }
        if (!fs::create_directory(stage)) throw std::runtime_error("working directory already exists");
    }
    Workspace(const Workspace&) = delete;
    ~Workspace() {
        std::error_code ec;
        fs::remove_all(stage, ec);
    }
    void publish() const {
        for (auto name : files) fs::rename(stage/name, root/name);
    }
};

std::ofstream sink(const fs::path& path) {
    std::ofstream stream;
    stream.exceptions(std::ios::badbit | std::ios::failbit);
    stream.open(path, std::ios::binary);
    return stream;
}

void envelope(std::string& buffer, const Analysis& a, std::string_view json) {
    buffer = "{\"quality_score\":";
    char score[32];
    const auto result = std::to_chars(score, score+sizeof score, a.quality_score, std::chars_format::fixed, 4);
    buffer.append(score, result.ptr);
    buffer += a.degraded() ? ",\"degraded\":true" : ",\"degraded\":false";
    buffer += ",\"degraded_reasons\":[";
    bool first = true;
    for (auto reason : a.degraded_reasons) {
        if (!first) buffer += ',';
        detail::quote(buffer, reason);
        first = false;
    }
    buffer += "],\"tokens\":";
    buffer += std::to_string(a.tokens);
    buffer += ",\"session\":";
    buffer += json;
    buffer += '}';
}

struct Location {
    std::streamoff offset;
    std::size_t length;
};
struct Rows {
    std::vector<Location> records;
    std::vector<std::uint32_t> sizes;
};
struct Group {
    std::map<std::string, Rows> topics;
    std::string_view primary;
    U64 stratum = 0, rank = 0;
    bool validation = false;
};
using Groups = std::map<std::string, Group>;

std::string group_key(const Session& session) {
    if (!session.repository.empty()) return "repo:" + session.repository;
    if (!session.topic.empty()) return "topic:" + session.topic;
    return "untagged";
}

// Each repository votes once, in its most frequent retained topic. Cumulative
// rounding apportions validation groups even across many singleton strata.
void split(Groups& groups, const Config& config) {
    if (groups.empty()) return;
    std::vector<Group*> order;
    for (auto& [key, group] : groups) {
        std::size_t largest = 0;
        for (const auto& [topic, rows] : group.topics) {
            if (rows.records.size() > largest) {
                largest = rows.records.size();
                group.primary = topic;
            }
        }
        group.stratum = detail::mix(xxh3(group.primary) ^ config.seed);
        group.rank = detail::mix(xxh3(key) ^ config.seed);
        order.push_back(&group);
    }
    std::stable_sort(order.begin(), order.end(), [](const Group* a, const Group* b) {
        return std::tie(a->stratum, a->primary, a->rank) < std::tie(b->stratum, b->primary, b->rank);
    });
    const auto n = order.size();
    auto target = static_cast<std::size_t>(std::round(config.val_fraction * static_cast<double>(n)));
    if (n >= 2 && config.val_fraction > 0 && config.val_fraction < 1)
        target = std::clamp(target, std::size_t{1}, n-1);
    std::size_t assigned = 0;
    for (std::size_t begin = 0; begin < n;) {
        auto end = begin+1;
        while (end < n && order[begin]->primary == order[end]->primary) ++end;
        const auto cumulative = static_cast<std::size_t>(std::round(
            static_cast<double>(target) * static_cast<double>(end) / static_cast<double>(n)));
        for (std::size_t i = 0; i < cumulative-assigned; ++i) order[begin+i]->validation = true;
        assigned = cumulative;
        begin = end;
    }
}

void write_packs(const Groups& groups, const Workspace& work, const Config& config, Stats& stats) {
    std::ifstream spool;
    spool.exceptions(std::ios::badbit | std::ios::failbit);
    spool.open(work.stage/"sessions.bin", std::ios::binary);
    auto train = sink(work.stage/files[0]);
    auto val = sink(work.stage/files[1]);
    std::string record;
    std::streamoff cursor = 0;
    for (const auto& [key, group] : groups) {
        auto& dest = group.validation ? val : train;
        for (const auto& [topic, rows] : group.topics) {
            std::string prefix = "{\"group\":";
            detail::quote(prefix, key);
            prefix += ",\"topic\":";
            detail::quote(prefix, topic);
            prefix += ",\"context_len\":" + std::to_string(config.context_len) + ",\"tokens\":";
            const auto bins = pack_ffd(rows.sizes, config.context_len);
            (group.validation ? stats.val_bins : stats.train_bins) += bins.size();
            (group.validation ? stats.val_sessions : stats.train_sessions) += rows.records.size();
            for (const auto& bin : bins) {
                stats.packed_tokens += bin.tokens;
                dest << prefix << std::to_string(bin.tokens) << ",\"sessions\":[";
                bool first = true;
                for (auto i : bin.indices) {
                    const auto [offset, length] = rows.records[i];
                    if (offset != cursor) spool.seekg(offset, std::ios::beg);
                    record.resize(length);
                    spool.read(record.data(), static_cast<std::streamsize>(length));
                    cursor = offset + static_cast<std::streamoff>(length);
                    if (!first) dest.put(',');
                    dest << record;
                    first = false;
                }
                dest << "]}\n";
            }
        }
    }
    train.close();
    val.close();
    const auto count = stats.val_bins + stats.train_bins;
    if (count) stats.utilization = static_cast<double>(stats.packed_tokens) /
                                   (static_cast<double>(count) * config.context_len);
}

void ingest(std::istream& input, const Workspace& work, const Config& config, Groups& groups, Stats& stats) {
    auto quarantine = sink(work.stage/files[2]);
    auto oversize = sink(work.stage/files[3]);
    auto malformed = sink(work.stage/files[4]);
    auto spool = sink(work.stage/"sessions.bin");
    std::streamoff offset = 0;
    Deduplicator dedup(config);
    detail::Scratch scratch;
    std::string line, buffer;
    while (std::getline(input, line)) {
        ++stats.lines;
        if (!line.empty() && line.back() == '\r') line.pop_back();
        Session session;
        try {
            session = parse_session(line);
        } catch (const std::invalid_argument&) {
            ++stats.malformed;
            buffer = "{\"line\":" + std::to_string(stats.lines) + ",\"raw_bytes\":";
            detail::quote(buffer, line, true);
            malformed << buffer << "}\n";
            continue;
        }
        stats.estimated += session.tokens == 0;
        const auto a = detail::analyze(session, config, scratch);
        // No rejected record may reach either dedup index or the packing spool.
        if (a.degraded() || a.tokens > config.context_len) {
            envelope(buffer, a, line);
            if (a.degraded()) {
                ++stats.quarantined;
                quarantine << buffer << '\n';
            } else {
                ++stats.oversize;
                oversize << buffer << '\n';
            }
            continue;
        }
        switch (dedup.insert(session, a.signature)) {
        case Match::exact: ++stats.exact; continue;
        case Match::near_duplicate: ++stats.near_duplicates; continue;
        case Match::unique: break;
        }
        envelope(buffer, a, line);
        auto& rows = groups[group_key(session)].topics[session.topic];
        rows.records.push_back({offset, buffer.size()});
        rows.sizes.push_back(static_cast<std::uint32_t>(a.tokens));
        spool << buffer;
        offset += static_cast<std::streamoff>(buffer.size());
    }
    if (input.bad() || !input.eof()) throw std::runtime_error("input read failed");
    quarantine.close();
    oversize.close();
    malformed.close();
    spool.close();
}
} // namespace

Stats curate(std::istream& input, const std::filesystem::path& output, const Config& config) {
    config.validate();
    Workspace work(output);
    Stats stats;
    Groups groups;
    ingest(input, work, config, groups, stats);
    split(groups, config);
    write_packs(groups, work, config, stats);
    work.publish();
    return stats;
}
} // namespace trace_curator
