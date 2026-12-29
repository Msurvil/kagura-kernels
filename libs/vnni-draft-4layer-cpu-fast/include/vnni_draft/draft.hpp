#pragma once

#include <array>
#include <bit>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <span>
#include <vector>

namespace vnni_draft {

inline constexpr std::size_t block_size = 32;
inline constexpr std::size_t layer_count = 4;
inline constexpr std::size_t max_top_k = 64;
inline constexpr std::size_t max_steps = 6;

constexpr std::size_t blocks_for(std::size_t length) noexcept {
    return length / block_size + (length % block_size != 0);
}

// E8M0 followed by 32 E2M1 values. The low nibble comes first.
struct Mxfp4 {
    std::uint8_t exponent = 127;
    std::array<std::uint8_t, 16> packed{};
};
static_assert(sizeof(Mxfp4) == 17);

constexpr float scale_for(std::uint8_t exponent) noexcept {
    if (exponent == 0) return std::bit_cast<float>(0x00400000u);
    if (exponent == 255) return std::bit_cast<float>(0x7fc00000u);
    return std::bit_cast<float>(static_cast<std::uint32_t>(exponent) << 23);
}

struct Q8 {
    float scale = 0;
    std::array<std::int8_t, block_size> values{};
};

// All conversions zero-pad the last block on input and trim it on output.
void pack(std::span<const float> values, std::span<Mxfp4> output);
void unpack(std::span<const Mxfp4> blocks, std::span<float> output);
void quantize(std::span<const float> values, std::span<Q8> output);

enum class Backend { automatic, scalar, avx2, avx_vnni };
bool available(Backend backend) noexcept;
Backend best_backend() noexcept;
float dot(std::span<const Mxfp4> weights, std::span<const Q8> activation,
          Backend backend = Backend::automatic);

class Matrix {
public:
    Matrix(std::size_t rows, std::size_t columns);
    std::size_t rows() const noexcept { return rows_; }
    std::size_t columns() const noexcept { return columns_; }
    std::span<Mxfp4> row(std::size_t index);
    std::span<const Mxfp4> row(std::size_t index) const;
    std::span<const Mxfp4> blocks() const noexcept { return data_; }
private:
    std::size_t rows_, columns_;
    std::vector<Mxfp4> data_;
};

struct Shape {
    std::size_t hidden, intermediate, heads, head_dim, vocabulary, context;
};

struct Layer {
    explicit Layer(Shape shape);
    std::vector<float> attention_norm, ffn_norm;
    Matrix qkv, output, gate, up, down;
};

struct Model {
    explicit Model(Shape shape);
    const Shape shape;
    Matrix embedding;
    std::array<Layer, layer_count> layers;
    std::vector<float> final_norm;
    Matrix head;
};

struct Config {
    std::size_t threads = 1; // Includes the caller.
    std::size_t tile_rows = 64; // Multiple of 32.
    Backend backend = Backend::automatic;
};

struct Selection {
    std::size_t top_k = 1;
    // Empty scores the full vocabulary. Otherwise pass strictly increasing IDs.
    std::span<const std::uint32_t> shortlist{};
};

struct Candidate {
    std::uint32_t token = 0;
    float logit = 0;
};

struct Prediction {
    std::array<Candidate, max_top_k> best{};
    std::size_t count = 0;
    float confidence = 0; // Softmax probability of best[0] across all scored rows.
};

struct Draft {
    std::array<Prediction, max_steps> steps{};
    std::size_t count = 0;
    bool stopped = false;
};

// One single-caller session per sequence. Keep the model alive and immutable.
class Session {
public:
    explicit Session(const Model& model, Config config = {});
    Session(Model&&, Config = {}) = delete;
    ~Session();
    Session(const Session&) = delete;
    Session& operator=(const Session&) = delete;

    Backend backend() const noexcept;
    std::size_t position() const noexcept;
    void rewind(std::size_t position = 0);
    void prefill(std::span<const std::uint32_t> tokens);
    Prediction step(std::uint32_t input, Selection selection = {});
    // Includes the first proposal strictly below min_confidence, then stops.
    Draft draft(std::uint32_t seed, std::size_t steps = 4,
                float min_confidence = 0, Selection selection = {});
private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

} // namespace vnni_draft
