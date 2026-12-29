#include "check.hpp"

#include <memory>

int main() {
    test::each_pair([]<fp_cvt::format From, fp_cvt::format To> {
        using input_type = fp_cvt::storage_t<From>;
        using output_type = fp_cvt::storage_t<To>;
        for (std::size_t n = 0; n <= 73; ++n) {
            for (std::size_t offset : {0u, 1u, 3u}) {
                // Both buffers end at the sanitizer red zone. Prefix values
                // detect stores before the first element at unaligned starts.
                const auto size = n + offset;
                auto input = std::make_unique<input_type[]>(size);
                auto output = std::make_unique<output_type[]>(size);
                std::vector<input_type> original(size);
                for (std::size_t i = 0; i < size; ++i) {
                    const auto raw = static_cast<std::uint32_t>(i * 0x9e3779b9u + 0xa5u);
                    if constexpr (From == fp_cvt::format::fp32) input[i] = test::as_float(raw);
                    else input[i] = static_cast<input_type>(raw);
                    original[i] = input[i];
                }
                for (const auto path : {fp_cvt::backend::scalar, fp_cvt::backend::automatic,
                                        test::fast_path()}) {
                    for (std::size_t i = 0; i < size; ++i) output[i] = static_cast<output_type>(77);
                    CHECK(fp_cvt::convert<To, From>(input.get() + offset, output.get() + offset, n, path));
                    for (std::size_t i = 0; i < size; ++i) {
                        CHECK(test::bits(input[i]) == test::bits(original[i]));
                        const auto expected = i < offset ? static_cast<output_type>(77) :
                            fp_cvt::convert_one<To, From>(input[i]);
                        CHECK(test::bits(output[i]) == test::bits(expected));
                    }
                }
            }
        }
    });
}
