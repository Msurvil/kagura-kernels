#pragma once

#include "traj/parser.hpp"
#include "traj/redactor.hpp"

#include <cstdio>
#include <filesystem>
#include <fstream>
#include <memory>

namespace traj {

std::uint32_t crc32c(std::string_view bytes, std::uint32_t previous = 0);

struct Cleaning {
    std::size_t replacements{}, clamped{};
};

Cleaning encode(std::span<const TurnView> turns, const Redactor& redactor,
                std::size_t tool_limit, std::string& payload);
std::vector<TurnView> decode(std::string_view payload);

struct Entry {
    std::uint64_t offset, length, hash;
    std::uint32_t turns, crc;
};

class ShardWriter {
public:
    explicit ShardWriter(const std::filesystem::path& path);
    void append(std::string_view payload, std::uint64_t hash, std::uint32_t turns);
    void finish();
    std::uint64_t size() const { return count_; }

private:
    std::ofstream file_;
    struct CloseIndex { void operator()(std::FILE* f) const { std::fclose(f); } };
    std::unique_ptr<std::FILE, CloseIndex> index_;
    std::uint64_t offset_ = 64, count_ = 0;
    std::uint32_t index_crc_ = 0;
};

class ShardReader {
public:
    explicit ShardReader(const std::filesystem::path& path);
    std::uint64_t size() const { return count_; }
    Entry entry(std::uint64_t ordinal);
    // Views into the reader's buffer remain valid until the next read.
    std::span<const TurnView> read(std::uint64_t ordinal);

private:
    std::ifstream file_;
    std::uint64_t index_, count_;
    std::string payload_;
    std::vector<TurnView> turns_;
};

} // namespace traj
