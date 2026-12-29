#pragma once

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <future>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

namespace kv {

inline constexpr std::size_t page_size = 4096;
using Bytes = std::vector<std::byte>;

struct Options {
    std::uint64_t max_disk_bytes = 4ULL << 30;
    bool direct_io = true;
};

struct Stats {
    std::uint64_t checkpoints{};
    std::uint64_t logical_bytes{};
    std::uint64_t references{};
    std::uint64_t unique_pages{};
    std::uint64_t data_file_bytes{};  // includes reusable holes
    std::uint64_t wal_bytes{};
    std::uint64_t data_capacity_bytes{};
    std::uint64_t staging_bytes{};
};

class Corruption : public std::runtime_error {
public:
    using std::runtime_error::runtime_error;
};
class BudgetExceeded : public std::runtime_error {
public:
    using std::runtime_error::runtime_error;
};

class Store final {
public:
    static std::unique_ptr<Store> open_and_recover(const std::filesystem::path& directory,
                                                   Options options = {});
    ~Store(); // drains accepted requests
    Store(const Store&) = delete;
    Store& operator=(const Store&) = delete;

    // Requests are serialized in submission order. Observe failures with future::get().
    std::future<void> put(std::string key, Bytes payload, bool pinned = false);
    std::future<Bytes> get(std::string key);
    std::future<void> pin(std::string key, bool pinned = true);
    std::future<void> erase(std::string key);
    std::future<Stats> stats();

private:
    struct Impl;
    explicit Store(std::unique_ptr<Impl>);
    std::unique_ptr<Impl> impl_;
};

} // namespace kv
