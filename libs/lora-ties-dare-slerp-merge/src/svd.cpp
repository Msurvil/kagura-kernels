#include "svd.hpp"

#include <cmath>

namespace lora::detail {
namespace {

constexpr double epsilon = std::numeric_limits<double>::epsilon();

// Leave a unit vector v such that (I - 2 vv^T) x = beta e_1.
// A zero column gives the identity reflector.
double reflector(double* x, size_t n, const Kernels<double>& ops) {
    const double squared = ops.dot(x, x, n);
    double length = std::sqrt(squared);
    if (!std::isnormal(squared)) {
        length = 0;
        for (size_t i = 0; i < n; ++i) length = std::hypot(length, x[i]);
        if (length == 0) return 0;
    }
    const double beta = -std::copysign(length, x[0]);
    const double head = std::abs(x[0]) / length;
    const double inv = 1 / std::sqrt(2 * (1 + head));
    for (size_t i = 1; i < n; ++i) x[i] = (x[i] / length) * inv;
    x[0] = std::copysign((1 + head) * inv, x[0]);
    return beta;
}

void reflect(double* y, const double* v, size_t n, const Kernels<double>& ops) {
    ops.axpy(y, v, -2 * ops.dot(y, v, n), n);
}

size_t block_size(size_t n, size_t rank, const Options& options) {
    if (options.solver == Solver::Exact) return n;
    return rank + std::min(n - rank, options.oversampling);
}

size_t subspace_size(size_t n, size_t block, size_t iterations) {
    // Saturate before multiplication, including for very large iteration counts.
    return iterations >= (n - 1) / block ? n : block * (iterations + 1);
}

} // namespace

void ThinQR::factor(const Kernels<double>& ops) {
    for (size_t i = 0; i < diagonal.size(); ++i) {
        double* v = packed.data() + i * width + i;
        diagonal[i] = reflector(v, width - i, ops);
        for (size_t j = i + 1; j < packed.size() / width; ++j)
            reflect(packed.data() + j * width + i, v, width - i, ops);
    }
}

void ThinQR::expand(double* x, const Kernels<double>& ops) const {
    std::fill(x + diagonal.size(), x + width, 0.0);
    for (size_t i = diagonal.size(); i-- > 0;)
        reflect(x + i, packed.data() + i * width + i, width - i, ops);
}

Svd::Svd(size_t height, size_t width, size_t rank, const Options& config, Backend backend)
    : matrix(product(height, width)), left(product(height, rank)), right(product(width, rank)),
      sigma(rank), ops(kernels<double>(backend)), m(height), n(width), r(rank),
      block(block_size(n, rank, config)), extent(subspace_size(n, block, config.power_iterations)),
      options(config),
      basis(extent < n ? product(extent, m) : 0),
      sample(extent < n ? product(extent, n) : 0),
      projection(sample.size()), d(extent), e(extent), ut(product(extent, extent)), vt(ut.size()),
      column(m), scratch(m) {}

size_t Svd::bytes() const noexcept {
    return sizeof(double) * (matrix.size() + left.size() + right.size() + sigma.size() +
        basis.size() + sample.size() + projection.size() + d.size() + e.size() +
        ut.size() + vt.size() + column.size() + scratch.size());
}

// Reorthogonalize the new block against the entire basis on each half-step.
// A deflated direction can stay zero since the projected SVD ignores it.
void Svd::orthogonalize(double* data, size_t width, size_t first) {
    for (size_t i = first; i < first + block; ++i) {
        double* v = data + i * width;
        const double initial = std::sqrt(ops.dot(v, v, width));
        for (int pass = 0; pass < 2; ++pass) {
            for (size_t j = 0; j < i; ++j) {
                const double* prev = data + j * width;
                ops.axpy(v, prev, -ops.dot(v, prev, width), width);
            }
        }
        const double length = std::sqrt(ops.dot(v, v, width));
        if (length <= epsilon * width * initial) std::fill_n(v, width, 0.0);
        else ops.scale(v, 1 / length, width);
    }
}

void Svd::project() {
    // Randomized block Lanczos bidiagonalization. Keep all left blocks Q,
    // and save X^T Q before removing earlier directions from each right block.
    const auto seed = options.seed ^ UINT64_C(0x36e259fda88c1305);
    for (size_t i = 0; i < block * n; ++i)
        sample[i] = double(random_word(seed, i) >> 11) * 0x1p-52 - 1;
    for (size_t first = 0; first < extent; first += block) {
        orthogonalize(sample.data(), n, first);
        for (size_t i = 0; i < m; ++i)
            for (size_t j = first; j < first + block; ++j)
                basis[j * m + i] = ops.dot(matrix.data() + i * n, sample.data() + j * n, n);
        orthogonalize(basis.data(), m, first);
        for (size_t j = first; j < first + block; ++j) {
            std::fill_n(scratch.data(), n, 0.0);
            for (size_t i = 0; i < m; ++i)
                ops.axpy(scratch.data(), matrix.data() + i * n, basis[j * m + i], n);
            for (size_t i = 0; i < n; ++i) projection[i * extent + j] = scratch[i];
            if (j + block < extent)
                std::copy_n(scratch.data(), n, sample.data() + (j + block) * n);
        }
    }
}

void Svd::bidiagonalize(double* x, size_t height, size_t width) {
    // Store left reflectors on and below the diagonal, right reflectors above.
    // Accumulate the column projection along contiguous rows.
    for (size_t k = 0; k < width; ++k) {
        const size_t tail = width - k - 1;
        for (size_t i = k; i < height; ++i) column[i] = x[i * width + k];
        d[k] = reflector(column.data() + k, height - k, ops);
        std::fill_n(scratch.data(), tail, 0.0);
        for (size_t i = k; i < height; ++i) {
            double* row = x + i * width + k;
            row[0] = column[i];
            ops.axpy(scratch.data(), row + 1, column[i], tail);
        }
        if (!tail) break;
        for (size_t i = k; i < height; ++i)
            ops.axpy(x + i * width + k + 1, scratch.data(), -2 * column[i], tail);
        double* v = x + k * width + k + 1;
        e[k] = reflector(v, tail, ops);
        for (size_t i = k + 1; i < height; ++i)
            reflect(x + i * width + k + 1, v, tail, ops);
    }
}

void Svd::diagonalize(size_t width) {
    std::fill(ut.begin(), ut.end(), 0.0);
    std::fill(vt.begin(), vt.end(), 0.0);
    for (size_t i = 0; i < width; ++i) ut[i * width + i] = vt[i * width + i] = 1;

    // Rotate two rows of the transposed singular-vector accumulator.
    double c = 1, s = 0;
    auto turn = [&](std::vector<double>& z, size_t i, size_t j, double a, double b) {
        const double radius = std::hypot(a, b);
        c = radius == 0 ? 1 : a / radius;
        s = radius == 0 ? 0 : b / radius;
        ops.rotate(z.data() + i * width, z.data() + j * width, c, s, width);
        return radius;
    };

    size_t steps = 0;
    for (size_t hi = width - 1; hi > 0; ) {
        size_t lo = hi;
        while (lo && std::abs(e[lo - 1]) > epsilon * (std::abs(d[lo - 1]) + std::abs(d[lo])))
            --lo;
        if (lo == hi) {
            --hi;
            steps = 0;
            continue;
        }
        if (++steps > 128 * width) throw std::runtime_error("bidiagonal QR did not converge");

        // An interior zero diagonal permits a left sweep clearing its row.
        // A trailing zero instead permits a right sweep clearing its column.
        size_t zero = lo;
        for (; zero <= hi; ++zero) {
            const double adjacent = (zero == lo ? 0 : std::abs(e[zero - 1])) +
                                    (zero == hi ? 0 : std::abs(e[zero]));
            if (std::abs(d[zero]) <= epsilon * adjacent) break;
        }
        if (zero <= hi) {
            d[zero] = 0;
            if (zero == hi) {
                double carry = e[hi - 1];
                e[hi - 1] = 0;
                for (size_t i = hi; i-- > lo;) {
                    d[i] = turn(vt, i, hi, d[i], carry);
                    if (i > lo) { carry = -s * e[i - 1]; e[i - 1] *= c; }
                }
            } else {
                double carry = e[zero];
                e[zero] = 0;
                for (size_t i = zero + 1; i <= hi; ++i) {
                    d[i] = turn(ut, i, zero, d[i], carry);
                    if (i < hi) { carry = -s * e[i]; e[i] *= c; }
                }
            }
            continue;
        }

        // Use the eigenvalue of the trailing 2x2 of B^T B nearest its last
        // diagonal as a shift. Chase the resulting bulge on B itself.
        // Deflation can isolate a tiny block even after global normalization.
        // Scaling the implicit first rotation leaves the chase unchanged.
        const double previous = hi - 1 > lo ? e[hi - 2] : 0;
        const double unit = std::max({std::abs(d[lo]), std::abs(e[lo]), std::abs(previous),
            std::abs(d[hi - 1]), std::abs(e[hi - 1]), std::abs(d[hi])});
        const auto square = [unit](double x) { x /= unit; return x * x; };
        const double a = square(d[hi - 1]) + square(previous);
        const double b = (d[hi - 1] / unit) * (e[hi - 1] / unit);
        const double h = square(d[hi]) + square(e[hi - 1]);
        const double gap = (a - h) / 2;
        const double denom = gap + std::copysign(std::hypot(gap, b), gap);
        const double shift = denom == 0 ? h : h - b * (b / denom);
        double f = square(d[lo]) - shift, g = (d[lo] / unit) * (e[lo] / unit);
        if (f == 0 && g == 0) { f = d[lo]; g = e[lo]; }
        for (size_t i = lo; i < hi; ++i) {
            const double radius = turn(vt, i, i + 1, f, g);
            if (i > lo) e[i - 1] = radius;
            f = c * d[i] + s * e[i];
            e[i] = c * e[i] - s * d[i];
            g = s * d[i + 1];
            d[i + 1] *= c;
            d[i] = turn(ut, i, i + 1, f, g);
            f = c * e[i] + s * d[i + 1];
            d[i + 1] = c * d[i + 1] - s * e[i];
            if (i + 1 < hi) { g = s * e[i + 1]; e[i + 1] *= c; }
        }
        e[hi - 1] = f;
    }
}

void Svd::extract(double* x, size_t height, size_t width, double* u, double* v) {
    bidiagonalize(x, height, width);
    diagonalize(width);
    for (size_t j = 0; j < r; ++j) {
        size_t best = 0;
        for (size_t i = 1; i < width; ++i)
            if (std::abs(d[i]) > std::abs(d[best])) best = i;
        sigma[j] = std::abs(d[best]);
        double* a = u + j * height;
        double* b = v + j * width;
        std::copy_n(ut.data() + best * width, width, a);
        std::fill(a + width, a + height, 0.0);
        std::copy_n(vt.data() + best * width, width, b);
        if (d[best] < 0) ops.scale(a, -1, width);
        d[best] = 0;
        for (size_t k = width; k-- > 0;) {
            for (size_t i = k; i < height; ++i) column[i] = x[i * width + k];
            reflect(a + k, column.data() + k, height - k, ops);
            if (k + 1 < width)
                reflect(b + k + 1, x + k * width + k + 1, width - k - 1, ops);
        }
    }
}

Report Svd::factor() {
    double scale = 0;
    for (double value : matrix) {
        if (!std::isfinite(value)) throw std::overflow_error("nonfinite merge result");
        scale = std::max(scale, std::abs(value));
    }
    if (scale == 0) {
        std::fill(sigma.begin(), sigma.end(), 0.0);
        std::fill(left.begin(), left.end(), 0.0);
        std::fill(right.begin(), right.end(), 0.0);
        return {0, 0, 1};
    }
    for (double& value : matrix) value /= scale;
    const double norm = std::sqrt(ops.dot(matrix.data(), matrix.data(), matrix.size()));
    if (extent == n) {
        extract(matrix.data(), m, n, left.data(), right.data());
    } else {
        project();
        // X^T Q = V S W^T, so X is approximated by (Q W) S V^T.
        extract(projection.data(), n, extent, right.data(), sample.data());
        std::fill(left.begin(), left.end(), 0.0);
        for (size_t j = 0; j < r; ++j)
            for (size_t i = 0; i < extent; ++i)
                ops.axpy(left.data() + j * m, basis.data() + i * m, sample[j * extent + i], m);
    }
    const double kept = std::sqrt(ops.dot(sigma.data(), sigma.data(), r));
    for (double& value : sigma) value *= scale;
    if (!std::isfinite(scale * std::max(norm, kept)))
        throw std::overflow_error("unrepresentable Frobenius norm");
    return {scale * norm, scale * kept, std::min(1.0, kept / norm)};
}

} // namespace lora::detail
