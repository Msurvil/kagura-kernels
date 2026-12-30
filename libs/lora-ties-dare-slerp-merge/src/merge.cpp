#include <lora/merge.hpp>

#include "svd.hpp"

#include <cmath>
#include <functional>

namespace lora {
namespace {
using std::size_t;
using detail::product;

bool fraction(double x) { return x >= 0 && x <= 1; }

void validate(Shape shape, const Options& o) {
    if (!shape.rank_out || shape.rank_out > std::min(shape.rows, shape.cols))
        throw std::invalid_argument("expected 1 <= rank_out <= min(rows, cols)");
    product(shape.rows, shape.cols);
    if (o.method != Method::Linear && o.method != Method::TIES &&
        o.method != Method::DARE && o.method != Method::SLERP)
        throw std::invalid_argument("unknown merge method");
    if (o.solver != Solver::Exact && o.solver != Solver::Randomized)
        throw std::invalid_argument("unknown solver");
    if (!fraction(o.keep_fraction) || !fraction(o.t) ||
        !(o.drop_probability >= 0 && o.drop_probability < 1))
        throw std::invalid_argument("invalid fraction or interpolation parameter");
}

template<Real T>
void check_finite(std::span<const T> values) {
    for (T x : values)
        if (!std::isfinite(x)) throw std::domain_error("expected finite values");
}

template<Real T>
size_t validate_adapters(Shape shape, std::span<const Adapter<T>> adapters) {
    if (adapters.size() < 2) throw std::invalid_argument("at least two adapters required");
    size_t total = 0;
    for (const auto& adapter : adapters) {
        if (!adapter.rank || !std::isfinite(adapter.alpha) ||
            adapter.a.size() != product(adapter.rank, shape.cols) ||
            adapter.b.size() != product(shape.rows, adapter.rank))
            throw std::invalid_argument("invalid rank, scale or adapter dimensions");
        if (adapter.rank > std::numeric_limits<size_t>::max() - total)
            throw std::length_error("total rank overflow");
        total += adapter.rank;
        check_finite(adapter.a);
        check_finite(adapter.b);
    }
    return total;
}

double weight(std::span<const double> weights, size_t count, size_t i) {
    return weights.empty() ? 1.0 / double(count) : weights[i];
}

// Select a magnitude threshold, then spend the exact tie budget in row-major order.
template<Real T>
void trim(std::span<T> values, T* magnitudes, double fraction_kept) {
    const size_t n = values.size();
    // Compare fractions before rounding up so that e.g. 7% of 100 keeps seven.
    const auto whole = static_cast<size_t>(fraction_kept * double(n));
    const size_t keep = whole + (fraction_kept > double(whole) / double(n));
    if (keep >= n) return;
    if (keep == 0) {
        std::fill(values.begin(), values.end(), T(0));
        return;
    }
    for (size_t i = 0; i < n; ++i) magnitudes[i] = std::abs(values[i]);
    std::nth_element(magnitudes, magnitudes + keep - 1, magnitudes + n, std::greater<T>());
    const T cutoff = magnitudes[keep - 1];
    size_t ties = keep;
    for (size_t i = 0; i < keep; ++i) ties -= magnitudes[i] > cutoff;
    for (T& value : values) {
        const T magnitude = std::abs(value);
        if (magnitude == cutoff && ties) --ties;
        else if (magnitude <= cutoff) value = 0;
    }
}

template<Real T>
double angle_cosine(const T* x, const T* y, size_t n, const detail::Kernels<T>& ops) {
    double xx = ops.dot(x, x, n), yy = ops.dot(y, y, n);
    if (std::isnormal(xx) && std::isnormal(yy))
        return ops.dot(x, y, n) / std::sqrt(xx) / std::sqrt(yy);

    // Scale each vector independently when a squared norm is out of range.
    double sx = 0, sy = 0;
    for (size_t i = 0; i < n; ++i) {
        sx = std::max(sx, std::abs(double(x[i])));
        sy = std::max(sy, std::abs(double(y[i])));
    }
    if (sx == 0 || sy == 0) return 1;
    xx = yy = 0;
    double xy = 0;
    for (size_t i = 0; i < n; ++i) {
        const double a = x[i] / sx, b = y[i] / sy;
        xx += a * a;
        yy += b * b;
        xy += a * b;
    }
    return xy / std::sqrt(xx) / std::sqrt(yy);
}

template<Real T>
void interpolate(T* y, const T* x, size_t n, double t, const detail::Kernels<T>& ops) {
    if (t == 0) return;
    if (t == 1) {
        std::copy_n(x, n, y);
        return;
    }
    const double cosine = angle_cosine(x, y, n, ops);
    double a = 1 - t, b = t;
    // At opposite poles the shortest arc is nonunique.
    if (std::abs(cosine) < 1 - 1e-12) {
        const double angle = std::acos(cosine);
        const double sine = std::sin(angle);
        a = std::sin(a * angle) / sine;
        b = std::sin(b * angle) / sine;
    }
    ops.blend(y, x, T(a), T(b), n);
}

} // namespace

template<Real T>
struct Workspace<T>::Impl {
    const Shape shape;
    const Options options;
    const size_t total, rows, cols;
    const Backend backend;
    const detail::Kernels<T>& ops;
    const detail::Kernels<double>& f64;
    detail::ThinQR qb, qa;
    detail::Svd svd;
    std::vector<double> lifted;
    std::vector<T> merged, update, positive, negative, up, down;

    Impl(Shape s, size_t count, Options config)
        : shape(s), options(config), total(count),
          rows(config.method == Method::Linear ? std::min(s.rows, count) : s.rows),
          cols(config.method == Method::Linear ? std::min(s.cols, count) : s.cols),
          backend(detail::select_backend(config.backend)), ops(detail::kernels<T>(backend)),
          f64(detail::kernels<double>(backend)),
          qb(s.rows, config.method == Method::Linear ? count : 0),
          qa(s.cols, config.method == Method::Linear ? count : 0),
          svd(std::max(rows, cols), std::min(rows, cols), std::min({s.rank_out, rows, cols}),
              config, backend),
          lifted(config.method == Method::Linear ? std::max(s.rows, s.cols) : 0),
          merged(config.method == Method::Linear ? 0 : product(rows, cols)),
          update(config.method == Method::Linear ? s.cols : merged.size()),
          positive(config.method == Method::TIES ? merged.size() : 0),
          negative(positive.size()), up(positive.size()), down(positive.size()) {}

    void check(std::span<const Adapter<T>> adapters, std::span<const double> weights) const {
        if (validate_adapters(shape, adapters) != total)
            throw std::invalid_argument("workspace total rank mismatch");
        if (!weights.empty() && (weights.size() != adapters.size() ||
            (options.method != Method::Linear && options.method != Method::DARE)))
            throw std::invalid_argument("weights require one value per Linear or DARE adapter");
        check_finite(weights);
        const double max_votes = std::ldexp(1.0, std::numeric_limits<T>::digits);
        if (options.method == Method::TIES && double(adapters.size()) > max_votes)
            throw std::invalid_argument("too many adapters for exact vote counts");
    }

    size_t bytes() const noexcept {
        return svd.bytes() + sizeof(double) * (qb.packed.size() + qb.diagonal.size() +
            qa.packed.size() + qa.diagonal.size() + lifted.size()) +
            sizeof(T) * (merged.size() + update.size() + 4 * positive.size());
    }

    void linear_core(std::span<const Adapter<T>> adapters, std::span<const double> weights) {
        size_t offset = 0;
        for (const auto& a : adapters) {
            std::copy(a.a.begin(), a.a.end(), qa.packed.data() + offset * shape.cols);
            for (size_t j = 0; j < a.rank; ++j)
                for (size_t i = 0; i < shape.rows; ++i)
                    qb.packed[(offset + j) * shape.rows + i] = a.b[i * a.rank + j];
            offset += a.rank;
        }
        qb.factor(f64);
        qa.factor(f64);
        // The singular values of Qb (Rb D Ra^T) Qa^T are those of the core.
        // Transpose the core when necessary to keep the SVD input tall.
        const auto& lhs = rows >= cols ? qb : qa;
        const auto& rhs = rows >= cols ? qa : qb;
        const size_t width = std::min(rows, cols);
        std::fill(svd.matrix.begin(), svd.matrix.end(), 0.0);
        offset = 0;
        for (size_t k = 0; k < adapters.size(); ++k) {
            const auto& a = adapters[k];
            const double scale = weight(weights, adapters.size(), k) * (a.alpha / double(a.rank));
            for (size_t j = offset; j < offset + a.rank; ++j) {
                const size_t len = std::min(j + 1, width);
                for (size_t h = 0; h < len; ++h) lifted[h] = rhs.entry(j, h);
                for (size_t i = 0; i < std::min(j + 1, lhs.diagonal.size()); ++i)
                    f64.axpy(svd.matrix.data() + i * width, lifted.data(), scale * lhs.entry(j, i), len);
            }
            offset += a.rank;
        }
    }

    void adapter_row(const Adapter<T>& a, size_t i, T* dst) const {
        std::fill_n(dst, shape.cols, T(0));
        for (size_t j = 0; j < a.rank; ++j)
            ops.axpy(dst, a.a.data() + j * shape.cols, a.b[i * a.rank + j], shape.cols);
        ops.scale(dst, T(a.alpha / double(a.rank)), shape.cols);
    }

    void materialize(std::span<const Adapter<T>> adapters, std::span<T> out,
                     std::span<const double> weights) {
        const size_t n = out.size();
        std::fill(out.begin(), out.end(), T(0));
        if (options.method == Method::TIES) {
            for (auto* array : {&positive, &negative, &up, &down})
                std::fill(array->begin(), array->end(), T(0));
        }
        for (size_t k = 0; k < adapters.size(); ++k) {
            const auto& adapter = adapters[k];
            if (options.method == Method::Linear) {
                for (size_t i = 0; i < shape.rows; ++i) {
                    adapter_row(adapter, i, update.data());
                    ops.axpy(out.data() + i * shape.cols, update.data(),
                             T(weight(weights, adapters.size(), k)), shape.cols);
                }
                continue;
            }
            for (size_t i = 0; i < shape.rows; ++i)
                adapter_row(adapter, i, update.data() + i * shape.cols);
            check_finite<T>(update);
            if (options.method == Method::TIES) {
                trim<T>(update, out.data(), options.keep_fraction);
                ops.vote(update.data(), positive.data(), negative.data(), up.data(), down.data(), n);
            } else if (options.method == Method::DARE) {
                const double p = options.drop_probability;
                const auto threshold = static_cast<std::uint64_t>(std::ldexp(p, 64));
                for (size_t i = 0; i < n; ++i)
                    if (detail::random_word(options.seed, std::uint64_t(k) * n + i) < threshold)
                        update[i] = 0;
                ops.axpy(out.data(), update.data(), T(weight(weights, adapters.size(), k) / (1 - p)), n);
            } else if (k == 0) {
                std::copy(update.begin(), update.end(), out.begin());
            } else {
                interpolate(out.data(), update.data(), n, options.t, ops);
            }
        }
        if (options.method == Method::TIES) {
            for (size_t i = 0; i < n; ++i) {
                if (up[i] > down[i]) out[i] = positive[i] / up[i];
                else if (down[i] > up[i]) out[i] = negative[i] / down[i];
                else out[i] = 0;
            }
        }
        check_finite<T>(out);
    }

    Report run(std::span<const Adapter<T>> adapters, std::span<T> a, std::span<T> b,
               std::span<const double> weights) {
        check(adapters, weights);
        if (a.size() != product(shape.rank_out, shape.cols) ||
            b.size() != product(shape.rows, shape.rank_out))
            throw std::invalid_argument("incorrect output size");
        if (options.method == Method::Linear) {
            linear_core(adapters, weights);
        } else {
            materialize(adapters, merged, weights);
            if (rows >= cols) std::copy(merged.begin(), merged.end(), svd.matrix.begin());
            else for (size_t i = 0; i < rows; ++i)
                for (size_t j = 0; j < cols; ++j)
                    svd.matrix[j * rows + i] = merged[i * cols + j];
        }
        const Report result = svd.factor();
        std::fill(a.begin(), a.end(), T(0));
        std::fill(b.begin(), b.end(), T(0));
        for (size_t j = 0; j < svd.sigma.size(); ++j) {
            const double scale = std::sqrt(svd.sigma[j]);
            const double* u = (rows >= cols ? svd.left : svd.right).data() + j * rows;
            const double* v = (rows >= cols ? svd.right : svd.left).data() + j * cols;
            if (options.method == Method::Linear) {
                std::copy_n(u, rows, lifted.data());
                qb.expand(lifted.data(), f64);
                u = lifted.data();
            }
            for (size_t i = 0; i < shape.rows; ++i)
                b[i * shape.rank_out + j] = T(scale * u[i]);
            if (options.method == Method::Linear) {
                std::copy_n(v, cols, lifted.data());
                qa.expand(lifted.data(), f64);
                v = lifted.data();
            }
            for (size_t i = 0; i < shape.cols; ++i)
                a[j * shape.cols + i] = T(scale * v[i]);
        }
        check_finite<T>(a);
        check_finite<T>(b);
        return result;
    }
};

template<Real T>
Workspace<T>::Workspace(Shape shape, std::span<const Adapter<T>> adapters, Options options) {
    validate(shape, options);
    impl_ = std::make_unique<Impl>(shape, validate_adapters(shape, adapters), options);
}
template<Real T> Workspace<T>::~Workspace() = default;
template<Real T> Workspace<T>::Workspace(Workspace&&) noexcept = default;
template<Real T> Workspace<T>& Workspace<T>::operator=(Workspace&&) noexcept = default;

template<Real T>
Report Workspace<T>::merge(std::span<const Adapter<T>> adapters, std::span<T> a, std::span<T> b,
                           std::span<const double> weights) {
    return impl_->run(adapters, a, b, weights);
}

template<Real T>
void Workspace<T>::delta(std::span<const Adapter<T>> adapters, std::span<T> out,
                         std::span<const double> weights) {
    impl_->check(adapters, weights);
    if (out.size() != product(impl_->shape.rows, impl_->shape.cols))
        throw std::invalid_argument("incorrect dense output size");
    impl_->materialize(adapters, out, weights);
}

template<Real T> Backend Workspace<T>::backend() const noexcept { return impl_->backend; }
template<Real T> std::size_t Workspace<T>::scratch_bytes() const noexcept { return impl_->bytes(); }

template class Workspace<float>;
template class Workspace<double>;

} // namespace lora
