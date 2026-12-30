#include "prom_metrics/registry.hpp"
#include "text.hpp"

#include <algorithm>
#include <map>
#include <set>
#include <stdexcept>
#include <string_view>
#include <type_traits>
#include <variant>

namespace prom_metrics {
namespace {

enum class Kind { counter, gauge, histogram };

std::string_view type_name(Kind kind) {
    switch (kind) {
    case Kind::counter: return "counter";
    case Kind::gauge: return "gauge";
    case Kind::histogram: return "histogram";
    }
    throw std::invalid_argument("Unknown metric kind");
}

std::string format_labels(Labels& labels, Kind kind) {
    std::sort(labels.begin(), labels.end());
    std::string result;
    std::string_view previous;
    for (const auto& [key, value] : labels) {
        detail::validate_name(key, true);
        if (key == previous || (kind == Kind::histogram && key == "le")) {
            throw std::invalid_argument("Duplicate or reserved label");
        }
        previous = key;
        result += result.empty() ? '{' : ',';
        result += key;
        result += "=\"";
        result += detail::escape(value, true);
        result += '"';
    }
    if (!result.empty()) {
        result += '}';
    }
    return result;
}

struct Series {
    std::string suffix;
    std::variant<AtomicCounter, AtomicGauge, AtomicHistogram> metric;

    template<class T, class... Args>
    Series(std::string labels, std::in_place_type_t<T> tag, Args&&... args)
        : suffix(std::move(labels)), metric(tag, std::forward<Args>(args)...) {}
};

struct Family {
    Kind kind;
    std::string name;
    std::string open_name;
    std::string help, open_help;
    Scale scale;
    std::map<Labels, Series> series;

    std::set<std::string> reserved_names() const {
        if (kind == Kind::histogram) {
            return {name, name + "_bucket", name + "_sum", name + "_count", name + "_created"};
        }
        if (kind == Kind::counter) {
            return {name, open_name, open_name + "_created"};
        }
        return {name};
    }

    void render_histogram(std::string& out, const std::string& labels,
                          const AtomicHistogram& hist, bool open) const {
        const auto decimals = static_cast<unsigned>(scale);
        const auto bucket = [&] {
            out += name;
            out += "_bucket";
            if (labels.empty()) {
                out += '{';
            } else {
                out.append(labels, 0, labels.size() - 1);
                out += ',';
            }
            out += "le=\"";
        };
        hist.visit_finite([&](auto upper, auto hits) {
            bucket();
            detail::append_ticks(out, upper, decimals, open);
            out += "\"} ";
            detail::append_ticks(out, hits);
            out += '\n';
        });
        const auto count = hist.count();
        bucket();
        out += "+Inf\"} ";
        detail::append_ticks(out, count);
        out += '\n';
        out += name;
        out += "_sum";
        out += labels;
        out += ' ';
        detail::append_ticks(out, hist.sum(), decimals);
        out += '\n';
        out += name;
        out += "_count";
        out += labels;
        out += ' ';
        detail::append_ticks(out, count);
        out += '\n';
    }

    void render(std::string& out, bool open) const {
        const auto& header = open ? open_name : name;
        out += "# HELP ";
        out += header;
        out += ' ';
        out += open ? open_help : help;
        out += "\n# TYPE ";
        out += header;
        out += ' ';
        out += type_name(kind);
        out += '\n';
        for (const auto& [labels, item] : series) {
            if (kind == Kind::histogram) {
                render_histogram(out, item.suffix, std::get<AtomicHistogram>(item.metric), open);
                continue;
            }
            out += name;
            out += item.suffix;
            out += ' ';
            if (kind == Kind::counter) {
                detail::append_ticks(out, std::get<AtomicCounter>(item.metric).value());
            } else {
                detail::append_double(out, std::get<AtomicGauge>(item.metric).value());
            }
            out += '\n';
        }
    }
};

} // namespace

struct Registry::Impl {
    std::map<std::string, Family> families;
    std::map<std::string, const Family*> open_order;
    std::set<std::string> occupied;

    template<class T, class... Args>
    T& add(Kind kind, std::string name, std::string_view help, Labels labels,
           Scale scale, Args&&... args) {
        detail::validate_name(name, false);
        std::string base = name;
        if (kind == Kind::counter) {
            if (name.ends_with("_total")) {
                base.resize(base.size() - 6);
                detail::validate_name(base, false);
            } else {
                name += "_total";
            }
        }
        auto suffix = format_labels(labels, kind);
        auto escaped_help = detail::escape(help, false);
        auto add_series = [&](Family& family) -> T& {
            auto [entry, inserted] = family.series.try_emplace(
                std::move(labels), std::move(suffix), std::in_place_type<T>, std::forward<Args>(args)...);
            if (!inserted) {
                throw std::invalid_argument("Duplicate metric series");
            }
            return std::get<T>(entry->second.metric);
        };
        if (auto it = families.find(name); it != families.end()) {
            auto& existing = it->second;
            const auto& [keys, first] = *existing.series.begin();
            if (existing.kind != kind || existing.help != escaped_help || existing.scale != scale ||
                !std::equal(keys.begin(), keys.end(), labels.begin(), labels.end(),
                            [](const auto& a, const auto& b) { return a.first == b.first; })) {
                throw std::invalid_argument("Inconsistent metric family");
            }
            if constexpr (std::is_same_v<T, AtomicHistogram>) {
                const auto bounds = std::get<AtomicHistogram>(first.metric).bounds();
                if (!std::ranges::equal(bounds, args...)) {
                    throw std::invalid_argument("Inconsistent histogram bounds");
                }
            }
            return add_series(existing);
        }

        Family candidate{kind, name, base, std::move(escaped_help), detail::escape(help, true), scale, {}};
        auto reserved = candidate.reserved_names();
        for (const auto& symbol : reserved) {
            if (occupied.contains(symbol)) {
                throw std::invalid_argument("Metric family or sample name collision");
            }
        }
        add_series(candidate);
        auto created = families.emplace(name, std::move(candidate)).first;
        try {
            open_order.emplace(base, &created->second);
        } catch (...) {
            families.erase(created);
            throw;
        }
        occupied.merge(reserved);
        return std::get<T>(created->second.series.begin()->second.metric);
    }
};

Registry::Registry() : impl_(std::make_unique<Impl>()) {}
Registry::~Registry() = default;

AtomicCounter& Registry::add_counter(std::string name, std::string help, Labels labels) {
    return impl_->add<AtomicCounter>(Kind::counter, std::move(name), help, std::move(labels),
                                     Scale::units);
}

AtomicGauge& Registry::add_gauge(std::string name, std::string help, Labels labels) {
    return impl_->add<AtomicGauge>(Kind::gauge, std::move(name), help, std::move(labels),
                                   Scale::units);
}

AtomicHistogram& Registry::add_histogram(std::string name, std::string help,
                                         std::vector<std::uint64_t> bounds, Labels labels,
                                         Scale scale) {
    if (scale != Scale::units && scale != Scale::milli &&
        scale != Scale::micro && scale != Scale::nano) {
        throw std::invalid_argument("Invalid histogram scale");
    }
    return impl_->add<AtomicHistogram>(Kind::histogram, std::move(name), help, std::move(labels),
                                      scale, std::move(bounds));
}

void Registry::render_prometheus(std::string& out_buf, Format format) const {
    out_buf.clear();
    const Impl& data = *impl_;
    if (format == Format::open_metrics) {
        for (const auto& [name, family] : data.open_order) {
            family->render(out_buf, true);
        }
        out_buf += "# EOF\n";
    } else {
        for (const auto& [name, family] : data.families) {
            family.render(out_buf, false);
        }
    }
}

} // namespace prom_metrics
