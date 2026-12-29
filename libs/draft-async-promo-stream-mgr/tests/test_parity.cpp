#include "test_support.hpp"
#include "draft_promo/cpu_backend.hpp"
#include "draft_promo/sim_backend.hpp"

#include <array>
#include <bit>

namespace {

constexpr unsigned rounds = 256;
constexpr unsigned features = 16;
constexpr unsigned slots = 4;
constexpr unsigned layers = 2;
using Trace = std::array<std::uint32_t, rounds * layers * slots>;

constexpr int weight(unsigned expert, unsigned k) {
    return static_cast<int>(((expert + 3) * (k + 11)) % 31) - 15;
}

constexpr int input(unsigned round, unsigned k) {
    return static_cast<int>((round + 7 * k) % 23) - 11;
}

struct Model {
    std::array<std::array<float, features>, layers * slots> weights{};
    Trace scores{};

    static void copy(void* context, dp::Access a) noexcept {
        auto& model = *static_cast<Model*>(context);
        auto& row = model.weights[a.layer * slots + a.slot];
        for (unsigned k = 0; k < features; ++k) {
            row[k] = static_cast<float>(::weight(a.expert, k)) / 16.0f;
        }
    }

    static void compute(void* context, dp::Access a) noexcept {
        auto& model = *static_cast<Model*>(context);
        const auto index = a.layer * slots + a.slot;
        float sum = 0;
        for (unsigned k = 0; k < features; ++k) {
            const auto x = static_cast<float>(::input(static_cast<unsigned>(a.round), k)) / 8.0f;
            sum += model.weights[index][k] * x;
        }
        model.scores[a.round * layers * slots + index] = std::bit_cast<std::uint32_t>(sum);
    }
};

Trace run_trace(dp::StreamEventBackend& backend) {
    Model model;
    dp::PromotionManager manager(backend, {layers, slots, 2, 2});
    for (unsigned epoch = 0; epoch < rounds; ++epoch) {
        if (epoch) {
            CHECK(manager.begin_round(epoch));
        }
        dp::Fence copied;
        for (unsigned layer = 0; layer < layers; ++layer) {
            for (unsigned i = 0; i < 2; ++i) {
                const auto expert = layer * 1024 + epoch * 2 + i;
                const auto result = manager.try_promote(layer, expert, {Model::copy, &model, 3});
                CHECK(result.status == dp::Status::Submitted);
                CHECK(result.slot == (epoch % 2) * 2 + i);
                copied = result.fence;
            }
            CHECK(manager.try_promote(layer, 9999, test::idle()).status == dp::Status::BudgetExhausted);
        }
        CHECK(backend.wait(copied));
        dp::Fence computed;
        for (unsigned layer = 0; layer < layers; ++layer) {
            for (unsigned slot = 0; slot < (epoch ? slots : 2); ++slot) {
                const auto generation = epoch - (slot / 2 != epoch % 2 ? 1u : 0u);
                const auto expert = layer * 1024 + generation * 2 + slot % 2;
                const auto result = manager.try_read(layer, expert, {Model::compute, &model, 2});
                CHECK(result.status == dp::Status::Submitted && result.slot == slot);
                computed = result.fence;
            }
        }
        CHECK(backend.wait(computed));
        // Dyadic inputs keep every product and partial sum exactly representable.
        for (unsigned layer = 0; layer < layers; ++layer) {
            for (unsigned slot = 0; slot < (epoch ? slots : 2); ++slot) {
                const auto expert = manager.inspect(layer, slot)->expert;
                int sum = 0;
                for (unsigned k = 0; k < features; ++k) {
                    sum += ::weight(expert, k) * ::input(epoch, k);
                }
                const auto reference = std::bit_cast<std::uint32_t>(static_cast<float>(sum) / 128.0f);
                CHECK(model.scores[(epoch * layers + layer) * slots + slot] == reference);
            }
        }
    }
    return model.scores;
}

} // namespace

int main() {
    dp::SimBackend sim(8);
    dp::CpuBackend cpu(8);
    const auto expected = ::run_trace(sim);
    CHECK(::run_trace(cpu) == expected);
    CHECK(::run_trace(sim) == expected);
}
