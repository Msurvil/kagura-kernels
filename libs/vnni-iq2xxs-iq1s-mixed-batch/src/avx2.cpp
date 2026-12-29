#include "simd.hpp"

namespace vnni_iq::detail {
const Kernels avx2{dot<Format::iq2_xxs>, dot<Format::iq1_s>};
}
