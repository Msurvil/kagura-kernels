#pragma once

#include <cstddef>
#include <cstdint>
#include <limits>
#include <memory>
#include <span>

namespace serve_sampler {

using TokenId = std::uint32_t;
inline constexpr TokenId no_token = std::numeric_limits<TokenId>::max();

enum class Backend { automatic, scalar, avx2 };
enum class Math { exact, fast };

struct Parameters {
    float repetition_penalty = 1.0f;
    float frequency_penalty = 0.0f;
    float presence_penalty = 0.0f;
    std::size_t history_window = std::numeric_limits<std::size_t>::max();
    float temperature = 1.0f;
    std::size_t top_k = 0;
    double min_p = 0.0;
    double top_p = 1.0;
};

enum class Status {
    ok,
    invalid_size,
    invalid_parameters,
    invalid_history,
    invalid_logit,
    all_masked
};

struct Sample {
    Status status;
    TokenId token;
};

struct Candidate {
    TokenId id;
    double probability;
};

[[nodiscard]] bool avx2_available() noexcept;

class SamplerPipeline {
public:
    // Allocates all storage. An explicitly requested unavailable backend throws.
    explicit SamplerPipeline(std::size_t capacity,
                             Backend backend = Backend::automatic,
                             Math math = Math::exact);
    ~SamplerPipeline();
    SamplerPipeline(const SamplerPipeline&) = delete;
    SamplerPipeline& operator=(const SamplerPipeline&) = delete;

    [[nodiscard]] Backend backend() const noexcept;
    [[nodiscard]] std::size_t capacity() const noexcept;

    // History is oldest first. The seed specifies one independent draw.
    [[nodiscard]] Sample sample(std::span<const float> logits, const Parameters& params,
                                std::uint64_t seed,
                                std::span<const TokenId> history = {}) noexcept;

    // Borrowed until the next call to sample(). Empty after an error.
    [[nodiscard]] std::span<const Candidate> distribution() const noexcept;

private:
    struct Workspace;
    std::unique_ptr<Workspace> work_;
};

} // namespace serve_sampler
