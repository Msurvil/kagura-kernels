#define VNNI_IQ_USE_VNNI
#include "simd.hpp"

namespace vnni_iq::detail {
const Kernels avx_vnni{dot<Format::iq2_xxs>, dot<Format::iq1_s>};
}
