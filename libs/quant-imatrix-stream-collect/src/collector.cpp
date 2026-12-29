#include "imatrix/collector.hpp"
#include "kernels.hpp"

#include <algorithm>
#include <stdexcept>
#include <type_traits>
#include <utility>

namespace imatrix {
namespace {
void check_count(double count, std::uint64_t increment) {
    if (increment > Tensor::max_tokens - static_cast<std::uint64_t>(count))
        throw std::overflow_error("token count would lose FP64 precision");
}

void check_name(std::string_view name) {
    if (name.empty() || name.size() > 65535 || name.find('\0') != name.npos)
        throw std::invalid_argument("invalid tensor name");
}
} // namespace

Tensor::Tensor(std::size_t channels, Options options) : options_(options) {
    if (!channels || channels > std::numeric_limits<std::uint32_t>::max())
        throw std::invalid_argument("invalid tensor width");
    if (options.summation != Summation::exact && options.summation != Summation::fp64)
        throw std::invalid_argument("invalid summation mode");
    sums_.resize(channels);
    if (options.summation == Summation::exact) {
        exact_.resize(channels);
        low_.resize(channels);
    }
    if (options.variance) {
        means_.resize(channels);
        m2_.resize(channels);
    }
    if (options.max_abs) peaks_.resize(channels);
}

template<class T>
void Tensor::accumulate(std::span<const T> batch, Backend backend) {
    if (!channels() || batch.size() % channels())
        throw std::invalid_argument("expected whole rows of activations");
    const auto rows = batch.size() / channels();
    check_count(tokens_, rows);
    if (!rows) return;
    detail::BatchState state{channels(), tokens_, sums_.data(),
                            means_.empty() ? nullptr : means_.data(),
                            m2_.empty() ? nullptr : m2_.data(),
                            peaks_.empty() ? nullptr : peaks_.data(),
                            exact_.empty() ? nullptr : exact_.data(), low_.data()};
    detail::run(state, batch, backend);
    for (std::size_t j = 0; j < exact_.size(); ++j) {
        exact_[j].add(sums_[j]);
        if constexpr (std::is_same_v<T, float>) exact_[j].add(low_[j]);
        sums_[j] = exact_[j].rounded();
    }
    tokens_ += static_cast<double>(rows);
}

void Tensor::add(std::span<const float> batch, Backend backend) {
    accumulate(batch, backend);
}

void Tensor::add_bf16(std::span<const std::uint16_t> batch, Backend backend) {
    accumulate(batch, backend);
}

void Tensor::check_merge(const Tensor& other) const {
    if (!channels() || channels() != other.channels() || options_ != other.options_)
        throw std::invalid_argument("incompatible tensor statistics");
    check_count(tokens_, static_cast<std::uint64_t>(other.tokens_));
}

void Tensor::merge(const Tensor& other) {
    check_merge(other);
    if (!other.tokens_) return;
    const double total = tokens_ + other.tokens_;
    const double weight = other.tokens_ / total;
    for (std::size_t j = 0; j < channels(); ++j) {
        if (exact_.empty()) {
            sums_[j] += other.sums_[j];
        } else {
            exact_[j].merge(other.exact_[j]);
            sums_[j] = exact_[j].rounded();
        }
        if (options_.variance) {
            const double delta = other.means_[j] - means_[j];
            m2_[j] += other.m2_[j] + delta * delta * (tokens_ * weight);
            means_[j] += delta * weight;
        }
        if (options_.max_abs) peaks_[j] = std::max(peaks_[j], other.peaks_[j]);
    }
    tokens_ = total;
}

double Tensor::importance(std::size_t channel) const {
    if (!tokens_) throw std::domain_error("importance requires observations");
    return sums_.at(channel) / tokens_;
}

double Tensor::variance(std::size_t channel) const {
    if (!options_.variance) throw std::logic_error("variance tracking disabled");
    if (!tokens_) throw std::domain_error("variance requires observations");
    return m2_.at(channel) / tokens_;
}

Diagnostics Tensor::diagnose() const {
    if (!tokens_ || !channels()) throw std::domain_error("diagnostics require observations");
    Diagnostics result;
    std::vector<double> values(channels());
    double peak = 0;
    for (std::size_t j = 0; j < channels(); ++j) {
        values[j] = importance(j);
        if (values[j] == 0) result.dead_channels.push_back(j);
        peak = std::max(peak, values[j]);
    }
    auto middle = values.begin() + static_cast<std::ptrdiff_t>(channels() / 2);
    std::nth_element(values.begin(), middle, values.end());
    double median = *middle;
    if (channels() % 2 == 0)
        median = (median + *std::max_element(values.begin(), middle)) / 2;
    if (median > 0) result.max_to_median = peak / median;
    else if (peak > 0) result.max_to_median = std::numeric_limits<double>::infinity();
    return result;
}

Tensor& Collector::add_tensor(std::string name, std::size_t channels, Options options) {
    check_name(name);
    auto [it, inserted] = tensors_.try_emplace(std::move(name), channels, options);
    if (!inserted) throw std::invalid_argument("duplicate tensor name");
    return it->second;
}

const Tensor& Collector::at(std::string_view name) const {
    auto it = tensors_.find(name);
    if (it == tensors_.end()) throw std::out_of_range("unknown tensor");
    return it->second;
}

Tensor& Collector::at(std::string_view name) {
    return const_cast<Tensor&>(std::as_const(*this).at(name));
}

void Collector::merge(const Collector& other) {
    // Preflight every overlap and allocate new entries before mutating any sums.
    Tensors missing;
    for (const auto& [name, tensor] : other.tensors_) {
        auto it = tensors_.find(name);
        if (it == tensors_.end()) missing.emplace(name, tensor);
        else it->second.check_merge(tensor);
    }
    for (const auto& [name, tensor] : other.tensors_) {
        auto it = tensors_.find(name);
        if (it != tensors_.end()) it->second.merge(tensor);
    }
    tensors_.merge(missing);
}

Tensor merge(Tensor a, const Tensor& b) {
    a.merge(b);
    return a;
}

Collector merge(Collector a, const Collector& b) {
    a.merge(b);
    return a;
}

} // namespace imatrix
