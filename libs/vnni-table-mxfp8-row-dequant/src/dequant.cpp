#include "vnni_table_mxfp8_row_dequant.hpp"

namespace vnni_table_mxfp8 {

void dequantize_rows(const std::uint8_t* packed, const std::uint8_t* scales,
                    std::size_t row_dim, std::size_t batch,
                    float* output) noexcept {
    if (avx2_supported()) {
        detail::dequantize_rows_avx2(packed, scales, row_dim, batch, output);
    } else {
        dequantize_rows_scalar(packed, scales, row_dim, batch, output);
    }
}

}  // namespace vnni_table_mxfp8
