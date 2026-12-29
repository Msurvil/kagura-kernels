#define IQ_VNNI
#include "kernel.hpp"

namespace vnni_iq::detail {
Kernel vnni_kernel(Format f, unsigned r, unsigned t) noexcept { return lookup<false, true>(f, r, t); }
#if defined(IQ_CONTROLS)
Kernel forced_vnni(Format f, unsigned r, unsigned t) noexcept { return lookup<true, true>(f, r, t); }
#endif
} // namespace vnni_iq::detail
