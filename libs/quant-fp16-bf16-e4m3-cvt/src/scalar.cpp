#include "kernels.hpp"

namespace fp_cvt::detail {
namespace {

struct scalar {
    template<format From, format To>
    static void run(const void* source, void* destination, std::size_t count) noexcept {
        const auto* in = static_cast<const storage_t<From>*>(source);
        auto* out = static_cast<storage_t<To>*>(destination);
        for (std::size_t i = 0; i < count; ++i) {
            out[i] = convert_one<To, From>(in[i]);
        }
    }
};

} // namespace

constinit const table scalar_kernels = make_table<scalar>();

} // namespace fp_cvt::detail
