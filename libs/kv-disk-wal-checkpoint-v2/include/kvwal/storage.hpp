#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <memory>
#include <span>
#include <vector>

namespace kvwal {

enum class File { slab, wal, staging };

// Implementations must complete exact transfers or throw. replace_wal installs
// the synced staging file atomically and leaves an empty staging file.
class Storage {
public:
    virtual ~Storage() = default;
    virtual std::uint64_t size(File file) = 0;
    virtual void read(File file, std::uint64_t offset, std::span<std::byte> out) = 0;
    virtual void write(File file, std::uint64_t offset, std::span<const std::byte> in) = 0;
    virtual void resize(File file, std::uint64_t bytes) = 0;
    virtual void sync(File file) = 0;
    virtual void replace_wal() = 0;
};

// Takes an exclusive lock in an existing, dedicated directory.
std::unique_ptr<Storage> open_directory(const std::filesystem::path& directory);

class MemoryStorage : public Storage {
public:
    std::vector<std::byte>& image(File file) noexcept;
    std::uint64_t size(File file) override;
    void read(File file, std::uint64_t offset, std::span<std::byte> out) override;
    void write(File file, std::uint64_t offset, std::span<const std::byte> in) override;
    void resize(File file, std::uint64_t bytes) override;
    void sync(File) override {}
    void replace_wal() override;

private:
    std::array<std::vector<std::byte>, 3> files_;
};

} // namespace kvwal
