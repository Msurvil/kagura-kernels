#include "kernel.hpp"

namespace vnni_iq::detail {
Kernel avx2_kernel(Format f, unsigned r, unsigned t) noexcept { return lookup<false, false>(f, r, t); }
#if defined(IQ_CONTROLS)
Kernel forced_avx2(Format f, unsigned r, unsigned t) noexcept { return lookup<true, false>(f, r, t); }
#endif
} // namespace vnni_iq::detail
