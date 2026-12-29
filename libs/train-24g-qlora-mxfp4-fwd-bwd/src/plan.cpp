#include "scalar.hpp"

#include <functional>
#include <initializer_list>
#include <stdexcept>

#if defined(QLORA_NATIVE) && defined(_MSC_VER)
#include <intrin.h>
#endif

namespace qlora {
namespace {

bool detect_native() noexcept {
#if !defined(QLORA_NATIVE)
    return false;
#elif defined(_MSC_VER)
    int regs[4]{};
    __cpuid(regs, 0);
    if (regs[0] < 7) return false;
    __cpuidex(regs, 1, 0);
    constexpr int features = (1 << 12) | (1 << 27) | (1 << 28); // FMA, OSXSAVE, AVX
    if ((regs[2] & features) != features || (_xgetbv(0) & 6) != 6) return false;
    __cpuidex(regs, 7, 0);
    return (regs[1] & (1 << 5)) != 0;
#else
    return __builtin_cpu_supports("avx2") && __builtin_cpu_supports("fma");
#endif
}

constexpr auto limit = std::numeric_limits<std::size_t>::max();

std::size_t multiply(std::size_t a, std::size_t b) {
    if (a && b > limit / a) throw std::overflow_error("tensor size overflow");
    return a * b;
}

std::size_t plus(std::size_t a, std::size_t b) {
    if (b > limit - a) throw std::overflow_error("tensor size overflow");
    return a + b;
}

template<Adapter T>
Memory requirements(Shape shape) {
    const auto [n, k, r, batch] = shape;
    if (!n || !k || !r || !batch) throw std::invalid_argument("dimensions must be positive");
    const auto width = plus(n, k);
    const auto adapters = multiply(r, width);
    constexpr auto bytes = sizeof(Compute<T>);
    const auto scratch = multiply(multiply(batch, r), bytes);
    return {
        multiply(multiply(n, shape.blocks_per_row()), sizeof(Block)),
        multiply(adapters, sizeof(T)),
        multiply(adapters, bytes),
        multiply(multiply(batch, width), 2 * bytes),
        scratch,
        multiply(scratch, 2),
        multiply(multiply(n, k), bytes)
    };
}

// Check sizes and write conflicts before touching any output. Read-only views may alias.
struct Range {
    const void* begin;
    const void* end;
    bool writable;

    template<class T>
    Range(std::span<T> view, std::size_t expected) : writable(!std::is_const_v<T>) {
        if (view.size() != expected) throw std::invalid_argument("incorrect tensor extent");
        begin = view.data();
        end = view.data() + view.size();
    }
};

void validate(std::initializer_list<Range> buffers) {
    constexpr std::less<const void*> less{};
    for (auto i = buffers.begin(); i != buffers.end(); ++i) {
        for (auto j = buffers.begin(); j != i; ++j) {
            if ((i->writable || j->writable) && less(i->begin, j->end) && less(j->begin, i->end))
                throw std::invalid_argument("overlapping writable buffer");
        }
    }
}

template<Adapter T>
void execute(const detail::Job<T>& job, Backend backend) noexcept {
#ifdef QLORA_NATIVE
    if constexpr (!std::same_as<T, double>) {
        if (avx2_available()) {
            detail::run_native(job, backend == Backend::avx2);
            return;
        }
    }
#else
    (void)backend;
#endif
    detail::run<detail::Scalar<Compute<T>>>(job);
}

} // namespace

bool avx2_available() noexcept {
    static const bool available = detect_native();
    return available;
}

template<Adapter T>
Plan<T>::Plan(Shape shape, Real alpha, Backend backend)
    : shape_(shape), backend_(backend), memory_(requirements<T>(shape)) {
    if (!std::isfinite(alpha)) throw std::invalid_argument("alpha must be finite");
    gain_ = alpha / static_cast<Real>(shape.r);
    const bool native = !std::same_as<T, double> && avx2_available();
    if (backend == Backend::automatic) backend_ = native ? Backend::avx2 : Backend::scalar;
    else if (backend == Backend::avx2 && !native)
        throw std::invalid_argument("AVX2/FMA unavailable for this plan");
    else if (backend != Backend::scalar && backend != Backend::avx2)
        throw std::invalid_argument("unknown backend");
}

template<Adapter T>
void Plan<T>::forward(Weights<T> weights, std::span<const Real> x, std::span<Real> y,
                      Workspace<Real>& workspace) const {
    const auto [n, k, r, batch] = shape_;
    if (workspace.storage_.size() < batch * r)
        throw std::invalid_argument("insufficient forward workspace");
    auto scratch = workspace.storage_.first(batch * r);
    validate({{weights.base, n * shape_.blocks_per_row()}, {weights.a, r * k}, {weights.b, n * r},
              {x, batch * k}, {y, batch * n}, {scratch, batch * r}});
    execute(detail::Job<T>{shape_, gain_, weights, x.data(), scratch.data(), y.data(), nullptr, {}},
            backend_);
    workspace.peak_ = std::max(workspace.peak_, scratch.size_bytes());
}

template<Adapter T>
void Plan<T>::backward(Weights<T> weights, std::span<const Real> x, std::span<const Real> dy,
                       Gradients<Real> gradients, Workspace<Real>& workspace) const {
    const auto [n, k, r, batch] = shape_;
    if (workspace.storage_.size() < 2 * batch * r)
        throw std::invalid_argument("insufficient backward workspace");
    auto scratch = workspace.storage_.first(2 * batch * r);
    validate({{weights.base, n * shape_.blocks_per_row()}, {weights.a, r * k}, {weights.b, n * r},
              {x, batch * k}, {dy, batch * n}, {gradients.da, r * k}, {gradients.db, n * r},
              {gradients.dx, batch * k}, {scratch, 2 * batch * r}});
    execute(detail::Job<T>{shape_, gain_, weights, x.data(), scratch.data(), nullptr, dy.data(), gradients},
            backend_);
    workspace.peak_ = std::max(workspace.peak_, scratch.size_bytes());
}

template class Plan<BFloat16>;
template class Plan<float>;
template class Plan<double>;

} // namespace qlora
