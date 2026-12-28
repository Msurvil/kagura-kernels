// SPDX-License-Identifier: MIT
#include "check.hpp"
#include "fixture.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <random>
#include <string_view>

using namespace safetensors;

namespace {
void mutate(fixture::Bytes& bytes, std::mt19937& rng) {
    const auto position = 8 + rng() % (bytes.size() - 8);
    const auto value = static_cast<std::byte>(rng() % 256);
    const auto it = bytes.begin() + static_cast<std::ptrdiff_t>(position);
    switch (rng() % 8) {
    case 0: bytes.resize(rng() % bytes.size()); return;
    case 1: bytes[rng() % 8] ^= static_cast<std::byte>(1u << (rng() % 8)); return;
    case 2: *it ^= static_cast<std::byte>(1u << (rng() % 8)); break;
    case 3: *it = value; break;
    case 4: bytes.erase(it); break;
    case 5: bytes.insert(it, value); break;
    case 6: {
        const auto count = std::min<std::size_t>(1 + rng() % 12, bytes.size() - position);
        std::fill_n(it, count, value);
        break;
    }
    default: {
        constexpr std::string_view alphabet = R"(\u089-,{}[]:" )";
        *it = static_cast<std::byte>(alphabet[rng() % alphabet.size()]);
        break;
    }
    }
    // In half the cases expose the entire mutated suffix to the JSON reader.
    if (rng() % 2) fixture::prefix(bytes, bytes.size() - 8);
}

void check_view(const FileView& view, const fixture::Bytes& bytes) {
    CHECK(view.payload_offset() >= 8 && view.payload_offset() <= bytes.size());
    for (const auto& tensor : view.tensors()) {
        CHECK(view.find(tensor.name) == &tensor);
        const auto [start, stop] = tensor.file_range;
        CHECK(view.payload_offset() <= start && start <= stop && stop <= bytes.size());
        CHECK(tensor.bytes.data() == bytes.data() + start);
        CHECK(tensor.bytes.size() == stop - start);
        // Check size by division so this oracle need not multiply untrusted dimensions.
        auto remaining = stop - start;
        if (!remaining) {
            CHECK(std::find(tensor.shape.begin(), tensor.shape.end(), 0u) != tensor.shape.end());
        } else {
            for (auto dim : tensor.shape) {
                CHECK(dim && remaining % dim == 0);
                remaining /= dim;
            }
            CHECK(remaining == element_size(tensor.dtype));
        }
        for (const auto& other : view.tensors()) {
            if (&tensor == &other || tensor.bytes.empty() || other.bytes.empty()) continue;
            CHECK(stop <= other.file_range.begin || start >= other.file_range.end);
        }
    }
    for (const auto& item : view.metadata()) CHECK(view.find_metadata(item.key) == &item);
}
} // namespace

int main() {
    constexpr unsigned runs = 20'000;
    std::mt19937 rng(0x5afe1234u);
    const std::array corpus{
        fixture::Builder().metadata("format", "sample").tensor("a", DType::U8, {2, 8})
            .tensor("b", DType::F64, {}).tensor("z", DType::BF16, {0}).finish(),
        fixture::raw_file(R"({"__metadata__":{"\u2603":"a\uD83D\uDE00\n雪","k":"v"}})"),
        fixture::raw_file(R"({"x":{"shape":[1,1,1],"dtype":"F8_E5M2","data_offsets":[0,1]}})", 1),
        fixture::raw_file(R"({"a":{"shape":[18446744073709551615,0],"data_offsets":[0,0],"dtype":"I32"}})")
    };
    const auto start = std::chrono::steady_clock::now();
    unsigned accepted = 0;
    for (unsigned i = 0; i < runs; ++i) {
        auto bytes = corpus[i % corpus.size()];
        mutate(bytes, rng);
        auto result = parse(bytes);
        if (const auto* error = std::get_if<Error>(&result)) {
            CHECK(error->position <= bytes.size());
        } else {
            ++accepted;
            check_view(std::get<FileView>(result), bytes);
        }
    }
    CHECK(accepted > 0 && accepted < runs);
    const auto elapsed = std::chrono::duration<double>(std::chrono::steady_clock::now() - start);
    std::cout << runs << " mutations, " << accepted << " accepted, " << elapsed.count() << " s\n";
}
