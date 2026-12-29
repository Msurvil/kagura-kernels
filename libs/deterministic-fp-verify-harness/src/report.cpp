#include <fpverify/harness.hpp>

#include <charconv>
#include <cmath>
#include <ostream>
#include <stdexcept>
#include <type_traits>

namespace fpverify {

Report verify(std::istream& p, std::istream& q, Backend backend) {
    backend = resolve_backend(backend);
    DumpReader left(p), right(q);
    if (left.count() != right.count()) throw std::runtime_error("record counts differ");
    Report report{backend, left.precision(), right.precision(), {}, {}};
    Record a, b;
    while (left.read(a)) {
        right.read(b);
        if (a.layer != b.layer || a.kind != b.kind || a.values.size() != b.values.size())
            throw std::runtime_error("layer, kind or tensor width differs between dumps");
        const auto vector = vector_metrics(a.values, b.values, backend);
        const auto logits = logit_metrics(a.values, b.values, backend);
        if (!logits.top1_match() && !report.first_flip_layer)
            report.first_flip_layer = a.layer;
        report.records.push_back({a.layer, a.kind, a.values.size(), vector, logits});
    }
    return report;
}

namespace {

const char* name(Precision precision) {
    switch (precision) {
    case Precision::FP32: return "FP32";
    case Precision::FP16: return "FP16";
    case Precision::BF16: return "BF16";
    }
    throw std::invalid_argument("invalid report precision");
}

// Locale-independent shortest round-trip representation, regardless of stream flags.
template<class T>
void number(std::ostream& out, T value) {
    if constexpr (std::is_floating_point_v<T>) {
        if (!std::isfinite(value)) throw std::invalid_argument("non-finite JSON number");
    }
    char buffer[64];
    const auto [end, error] = std::to_chars(buffer, buffer + sizeof buffer, value);
    if (error != std::errc{}) throw std::runtime_error("cannot encode JSON number");
    out.write(buffer, end - buffer);
}

void ranking(std::ostream& out, const Ranking& rank, std::size_t k) {
    out << R"({"argmax":)";
    number(out, rank.indices[0]);
    out << R"(,"margin":)";
    number(out, rank.margin);
    out << R"(,"tied":)" << (k > 1 && rank.margin == 0 ? "true" : "false");
    out << R"(,"top5":[)";
    for (std::size_t i = 0; i < k; ++i) {
        if (i) out << ',';
        number(out, rank.indices[i]);
    }
    out << "]}";
}

} // namespace

void write_json(std::ostream& out, const Report& report) {
    out << R"({"backend":")" << (report.backend == Backend::AVX2 ? "avx2" : "scalar")
        << R"(","precision_p":")" << name(report.precision_p)
        << R"(","precision_q":")" << name(report.precision_q)
        << R"(","first_flip_layer":)";
    if (report.first_flip_layer) number(out, *report.first_flip_layer);
    else out << "null";
    out << R"(,"records":[)";
    bool first = true;
    for (const auto& r : report.records) {
        const auto& l = r.logits;
        if (!l.k || l.k > l.p.indices.size()) throw std::invalid_argument("invalid report rank count");
        if (!first) out << ',';
        first = false;
        out << R"({"layer":)";
        number(out, r.layer);
        out << R"(,"kind":")" << (r.kind == Kind::Logits ? "logits" : "activation")
            << R"(","width":)";
        number(out, r.width);
        out << R"(,"cosine":)";
        number(out, r.vector.cosine);
        out << R"(,"rmse":)";
        number(out, r.vector.rmse);
        out << R"(,"max_abs":)";
        number(out, r.vector.max_abs);
        out << R"(,"kl_pq":)";
        number(out, l.kl);
        out << R"(,"js":)";
        number(out, l.js);
        out << R"(,"top1_overlap":)" << (l.top1_match() ? '1' : '0');
        out << R"(,"top5_overlap":)";
        number(out, l.top5_overlap());
        out << R"(,"p":)";
        ranking(out, l.p, l.k);
        out << R"(,"q":)";
        ranking(out, l.q, l.k);
        out << '}';
    }
    out << "]}\n";
    if (!out) throw std::runtime_error("JSON write failed");
}

} // namespace fpverify
