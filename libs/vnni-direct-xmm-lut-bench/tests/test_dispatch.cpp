#include "check.hpp"

int main() {
    using namespace xmm_lut;
    const auto cpu = xmm_lut::cpu_features();
    CHECK(!cpu.avx_vnni || cpu.avx2);
    std::printf("AVX2=%d  AVX-VNNI=%d\n", cpu.avx2, cpu.avx_vnni);
    PackedBlock<256> w[1]{};
    w[0].bytes.fill(0xaa);
    Q8 x[1]{};
    x[0].values.fill(128);
    for (const auto path : {Backend::scalar, Backend::gpr, Backend::direct_xmm,
                            static_cast<Backend>(100)}) {
        for (const auto dot : {Dot::automatic, Dot::avx2, Dot::avx_vnni,
                               static_cast<Dot>(100)}) {
            Result output[] = {{1, 2.0f}};
            const bool vector = path == Backend::gpr || path == Backend::direct_xmm;
            const bool supported = (dot == Dot::automatic && (path == Backend::scalar || vector))
                || (vector && dot == Dot::avx2 && cpu.avx2)
                || (vector && dot == Dot::avx_vnni && cpu.avx_vnni);
            const auto status = xmm_lut::gemv<256>({1, 1, 1}, w, x, output, {path, dot});
            CHECK(status == (supported ? Status::ok : Status::unsupported));
            CHECK(output[0].sum == (supported ? -32768 : 1));
            CHECK(output[0].scaled == (supported ? -32768.0f : 2.0f));
        }
    }
}
