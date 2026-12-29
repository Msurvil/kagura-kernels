#pragma once

#include <base_extractor/sha256.hpp>

#include <condition_variable>
#include <cstdio>
#include <exception>
#include <filesystem>
#include <fstream>
#include <memory>
#include <mutex>
#include <thread>

namespace base_extractor::detail {

namespace fs = std::filesystem;

std::ifstream open_input(const fs::path& path);
void read_exact(std::istream& input, char* data, std::size_t count);
void seek(std::istream& input, std::uint64_t offset);

// Single writer. An interrupted transaction leaves at most one .tmp sibling.
class AtomicFile {
public:
    explicit AtomicFile(const fs::path& path);
    ~AtomicFile();
    AtomicFile(const AtomicFile&) = delete;
    AtomicFile& operator=(const AtomicFile&) = delete;
    void write(std::string_view bytes);
    void commit();

private:
    fs::path path_, temp_;
    std::FILE* file_ = nullptr;
    bool committed_ = false;
};

void publish(const fs::path& path, std::string_view data);

// The producer fills one slot, updating tensor hashes as it reads. The
// consumer owns the other slot until the shard digest has absorbed it.
class Transfer {
public:
    static constexpr std::size_t chunk = 1024 * 1024;
    static constexpr std::size_t capacity = 2 * chunk;

    explicit Transfer(AtomicFile* output);
    ~Transfer();
    void append(std::string_view prefix);
    void read(std::istream& input, std::uint64_t size, Sha256* tensor = nullptr);
    std::string finish();

private:
    AtomicFile* output_;
    std::unique_ptr<char[]> pool_ = std::make_unique_for_overwrite<char[]>(capacity);
    char* active_ = pool_.get();
    std::size_t used_ = 0;
    Sha256 file_hash_;
    std::mutex mutex_;
    std::condition_variable changed_;
    std::string_view pending_;
    bool stopping_ = false;
    std::exception_ptr failure_;
    std::thread worker_;

    void flush();
    void consume();
    void stop();
};
static_assert(Transfer::capacity <= 16 * 1024 * 1024);

} // namespace base_extractor::detail
