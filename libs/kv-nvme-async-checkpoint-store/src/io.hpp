#pragma once

#include "hash.hpp"

namespace kv::detail {
struct Transfer {
    std::uint32_t slot;
    std::size_t offset;
    Fingerprint expected{};
};

class Files {
public:
    Files(const std::filesystem::path& directory, bool direct);
    ~Files();

    std::uint64_t data_size() const;
    std::uint64_t wal_size() const;
    void trim_data(std::uint64_t size);
    void seal_wal(std::uint64_t valid_size);
    void read_wal(std::uint64_t offset, std::span<std::byte> target);
    void append_wal(std::uint64_t offset, std::span<const std::byte> record);
    void replace_wal(std::span<const std::byte> record);
    void write_pages(std::span<const Transfer> plan, std::span<std::byte> source);
    void read_pages(std::span<const Transfer> plan, std::span<std::byte> destination);

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};
} // namespace kv::detail
