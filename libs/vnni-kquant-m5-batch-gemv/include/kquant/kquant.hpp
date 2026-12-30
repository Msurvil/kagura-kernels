#pragma once

#include <concepts>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <span>

namespace kquant {

struct SB4 {
    std::uint8_t low[128];
    std::uint8_t scales[8], mins[8];
    float scale, min_scale;
};

struct SB5 {
    std::uint8_t low[128], high[32];
    std::uint8_t scales[8], mins[8];
    float scale, min_scale;
};

struct SB6 {
    std::uint8_t low[128], high[64];
    std::int8_t scales[8];
    float scale;
};

struct Q8_1 {
    std::int8_t qs[32];
    float scale;
    std::int32_t sum_q;
};

static_assert(sizeof(SB4) == 152 && sizeof(SB5) == 184 && sizeof(SB6) == 204);
static_assert(sizeof(Q8_1) == 40 && offsetof(Q8_1, scale) == 32 && offsetof(Q8_1, sum_q) == 36);

template<class W>
concept Weight = std::same_as<W, SB4> || std::same_as<W, SB5> || std::same_as<W, SB6>;

// Pack logical codes in sub-block order. Invalid codes leave the destination unchanged.
template<Weight W>
bool pack_codes(W& dst, std::span<const std::uint8_t, 256> codes) noexcept;
Q8_1 quantize(std::span<const float, 32> values);

struct Shape {
    std::size_t rows, columns, tokens;
};

enum class Backend { automatic, scalar, avx2, vnni };
bool available(Backend backend) noexcept;
Backend best_backend() noexcept;

// One caller per engine. Construct before timing to start any background workers.
class Engine {
public:
    explicit Engine(std::size_t threads = 1);
    ~Engine();
    Engine(const Engine&) = delete;
    Engine& operator=(const Engine&) = delete;

    // Weights [row][block], activations [token][group], output [row][token].
    template<Weight W>
    void gemv(Shape shape, std::span<const W> weights, std::span<const Q8_1> activations,
              std::span<float> output, Backend backend = Backend::automatic);

private:
    class Pool;
    std::unique_ptr<Pool> pool_;
};

// Decode weights and multiply by the original floating-point activations.
template<Weight W, std::floating_point T>
void float_reference(Shape shape, std::span<const W> weights, std::span<const float> activations,
                     std::span<T> output) requires (std::same_as<T, float> || std::same_as<T, double>);

} // namespace kquant
