#include "check.hpp"
#include "llc_scratch/pool.hpp"

#include <array>
#include <bit>
#include <cstdint>

namespace test {

constexpr int width = 17;
constexpr int hidden = 37;
using Token = std::array<float, width>;

// Dyadic weights keep the entire reduction exactly representable in float.
constexpr float weight(int expert, int i, int j) {
    return static_cast<float>((expert * 7 + i * 11 + j * 3) % 17 - 8) / 16.0f;
}

void expert(const Token& input, int id, float* activation, float* output) {
    for (int j = 0; j < hidden; ++j) {
        float sum = 0;
        for (int i = 0; i < width; ++i) {
            sum += input[i] * test::weight(id, i, j);
        }
        activation[j] = sum > 0 ? sum : 0.0f;
    }
    for (int i = 0; i < width; ++i) {
        float sum = 0;
        for (int j = 0; j < hidden; ++j) {
            sum += activation[j] * test::weight(id + 1, j, i);
        }
        output[i] = sum;
    }
}

Token reference(const Token& input, int first, int second) {
    std::array<float, hidden> activation;
    Token a, b, result;
    test::expert(input, first, activation.data(), a.data());
    test::expert(input, second, activation.data(), b.data());
    for (int i = 0; i < width; ++i) {
        result[i] = a[i] * 0.75f + b[i] * 0.25f;
    }
    return result;
}

} // namespace test

int main() {
    using namespace llc_scratch;
    PerCoreScratchPool pool(1, 512);
    auto& arena = pool.worker(0);
    for (int round = 0; round < 256; ++round) {
        test::Token input;
        for (int i = 0; i < test::width; ++i) {
            input[i] = static_cast<float>((round * 13 + i * 5) % 23 - 11) / 8.0f;
        }
        const int first = round % 8, second = (first + 3) % 8;
        const auto expected = test::reference(input, first, second);
        auto result = arena.alloc<float>(test::width);
        CHECK(result);
        for (auto id : {first, second}) {
            ScratchFrame route(arena);
            auto output = arena.alloc<float>(test::width);
            CHECK(output);
            {
                ScratchFrame layer(arena);
                auto activation = arena.alloc<float>(test::hidden);
                CHECK(activation);
                test::expert(input, id, activation.data, output.data);
            }
            for (int i = 0; i < test::width; ++i) {
                if (id == first) {
                    result.data[i] = output.data[i] * 0.75f;
                } else {
                    result.data[i] += output.data[i] * 0.25f;
                }
            }
        }
        for (int i = 0; i < test::width; ++i) {
            CHECK(std::bit_cast<std::uint32_t>(result.data[i]) ==
                  std::bit_cast<std::uint32_t>(expected[i]));
        }
        CHECK(arena.reset_round() == ScratchError::none);
    }
}
