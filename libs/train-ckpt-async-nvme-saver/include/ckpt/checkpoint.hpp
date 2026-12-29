#pragma once

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <limits>
#include <memory>
#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace ckpt {

inline constexpr std::size_t max_name_bytes = 128;
inline constexpr std::size_t max_rank = 8;
inline constexpr std::uint32_t max_tensor_count = 65536;

enum class DType : std::uint8_t {
    u8 = 1, i8, u16, i16, u32, i32, u64, i64, f16, bf16, f32, f64
};

struct Metadata {
    std::uint64_t step{};
    std::uint64_t epoch{};
    double loss{};
};

// All views need to remain stable only until submit_snapshot returns.
struct TensorView {
    std::string_view name;
    DType dtype;
    std::span<const std::uint64_t> shape;
    std::span<const std::byte> bytes;
};

struct Tensor {
    std::string name;
    DType dtype;
    std::vector<std::uint64_t> shape;
    std::vector<std::byte> bytes;
};

struct Checkpoint {
    Metadata metadata;
    std::vector<Tensor> tensors;
};

struct SaverOptions {
    std::filesystem::path directory;
    std::size_t max_snapshot_bytes{};  // Sum of tensor byte lengths, per slot.
    std::uint32_t max_tensors = 256;
    std::size_t keep_last_k = 3;       // Zero disables pruning.
    bool pin_memory = false;          // Require page locking for both slots.
};

enum class SubmitResult { accepted, busy, invalid, too_large, closed, failed };

class AsyncCheckpointSaver {
public:
    explicit AsyncCheckpointSaver(SaverOptions options);
    ~AsyncCheckpointSaver();
    AsyncCheckpointSaver(const AsyncCheckpointSaver&) = delete;
    AsyncCheckpointSaver& operator=(const AsyncCheckpointSaver&) = delete;

    // Never waits for an earlier submission or disk I/O. Only accepted copies
    // are queued. Call flush or close to observe any background exception.
    SubmitResult submit_snapshot(Metadata metadata, std::span<const TensorView> tensors) noexcept;
    SubmitResult submit_snapshot(std::uint64_t step, std::span<const TensorView> tensors) noexcept {
        return submit_snapshot(Metadata{step}, tensors);
    }
    void flush();  // Wait for all submissions published before this call.
    void close();  // Stop accepting, drain and join. Safe to call repeatedly.

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

struct LoadLimits {
    std::uint64_t max_snapshot_bytes = std::numeric_limits<std::size_t>::max();
    std::uint32_t max_tensors = max_tensor_count;
};

class CheckpointLoader {
public:
    static Checkpoint load(const std::filesystem::path& file, LoadLimits limits = {});
    static Checkpoint load_latest(const std::filesystem::path& directory, LoadLimits limits = {});
};

std::uint32_t crc32c(std::span<const std::byte> data) noexcept;

} // namespace ckpt
