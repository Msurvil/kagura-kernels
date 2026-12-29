#include "spec_draft/report.hpp"

#include <charconv>
#include <utility>

namespace spec_draft {
namespace {

std::string number(auto value) {
    char buffer[64];
    const auto result = std::to_chars(buffer, buffer + sizeof(buffer), value);
    return {buffer, result.ptr};
}

std::string quoted(std::string_view value, bool csv) {
    std::string result = "\"";
    for (const auto ch : value) {
        if (ch == '"') result += csv ? "\"" : "\\";
        if (!csv && ch == '\\') result += '\\';
        result += ch;
    }
    result += '"';
    return result;
}

// JSON uses one object per bucket. CSV uses one row per metric so every
// section, including the conditional probabilities, fits the same columns.
class Writer {
public:
    explicit Writer(bool csv) : csv_(csv), text_(csv ? "section,bucket,metric,value\n" : "{") {}

    void begin(std::string_view section, bool list = false) {
        section_ = section;
        bucket_.clear();
        if (!csv_) {
            if (text_.size() > 1) text_ += ',';
            text_ += quoted(section, false);
            text_ += list ? ":[" : ":{";
        }
    }

    void entry(std::string_view key, std::string value) {
        if (csv_) {
            bucket_ = std::move(value);
        } else {
            if (text_.back() != '[') text_ += ',';
            text_ += '{';
            field(key, value);
        }
    }

    void end(bool list = false) {
        if (!csv_) text_ += list ? ']' : '}';
    }

    void field(std::string_view name, std::string_view value) {
        if (csv_) {
            text_ += section_;
            text_ += ',';
            text_ += bucket_;
            text_ += ',';
            text_ += name;
            text_ += ',';
        } else {
            if (text_.back() != '{') text_ += ',';
            text_ += quoted(name, false);
            text_ += ':';
        }
        text_ += value;
        if (csv_) text_ += '\n';
    }

    void totals(const Totals& t, std::uint64_t baseline) {
        field("rounds", number(t.rounds));
        field("drafted", number(t.drafted));
        field("accepted", number(t.accepted));
        field("rejections", number(t.rejections));
        field("committed", number(t.committed()));
        field("mean_committed", number(t.mean_committed()));
        field("accepted_fraction", number(t.accepted_fraction()));
        field("alpha", number(t.alpha()));
        field("total_us", number(t.time.total_us()));
        field("draft_us", number(t.time.draft_us));
        field("verify_us", number(t.time.verify_us));
        field("io_us", number(t.time.io_us));
        field("rollback_us", number(t.time.rollback_us));
        field("draft_share", number(t.time.share(t.time.draft_us)));
        field("verify_share", number(t.time.share(t.time.verify_us)));
        field("io_share", number(t.time.share(t.time.io_us)));
        field("rollback_share", number(t.time.share(t.time.rollback_us)));
        field("tokens_per_second", number(t.tokens_per_second()));
        field("speedup", number(t.speedup(baseline)));
    }

    std::string finish() {
        if (!csv_) text_ += "}\n";
        return std::move(text_);
    }

private:
    bool csv_;
    std::string text_, bucket_;
    std::string_view section_;
};

std::string report(const RoundProfiler& p, bool csv) {
    Writer out(csv);
    const auto& config = p.config();
    const auto analysis = p.analyze();
    const auto& drift = p.drift();
    out.begin("config");
    out.field("baseline_us", number(config.baseline_us));
    out.field("window_rounds", number(config.window_rounds));
    out.field("drift_threshold", number(config.drift_threshold));
    out.end();

    out.begin("totals");
    out.totals(p.totals(), config.baseline_us);
    out.end();
    out.begin("fit");
    out.field("alpha", number(analysis.fitted_alpha));
    out.field("geometric_mean_committed", number(analysis.geometric_mean_committed));
    out.end();

    out.begin("drift");
    out.field("ready", drift.ready ? "true" : "false");
    out.field("previous_alpha", number(drift.previous_alpha));
    out.field("recent_alpha", number(drift.recent_alpha));
    out.field("delta", number(drift.delta));
    const auto direction = drift.direction == Direction::rise ? "rise" :
                           drift.direction == Direction::fall ? "fall" : "steady";
    out.field("direction", quoted(direction, csv));
    out.field("rises", number(drift.rises));
    out.field("falls", number(drift.falls));
    out.field("last_change_round", number(drift.last_change_round));
    out.end();

    out.begin("phases", true);
    for (const auto& phase : p.phases()) {
        out.entry("phase_tag", quoted(phase.tag(), csv));
        out.totals(phase.totals, config.baseline_us);
        out.end();
    }
    out.end(true);

    const auto buckets = [&](std::string_view section, std::string_view key,
                             std::span<const Totals> groups) {
        out.begin(section, true);
        for (std::size_t i = 0; i < groups.size(); ++i) {
            out.entry(key, number(i));
            out.totals(groups[i], config.baseline_us);
            out.end();
        }
        out.end(true);
    };
    buckets("by_depth", "draft_len", p.by_depth());
    buckets("by_accepted", "accepted_len", p.by_accepted());

    out.begin("positions", true);
    for (std::size_t i = 1; i < p.by_depth().size(); ++i) {
        const auto& pos = analysis.positions[i];
        out.entry("position", number(i));
        out.field("offered", number(pos.offered));
        out.field("reached", number(pos.reached));
        out.field("accepted", number(pos.accepted));
        out.field("alpha", number(pos.alpha()));
        out.field("survival", number(pos.survival()));
        out.field("geometric_survival", number(pos.geometric_survival));
        out.end();
    }
    out.end(true);
    return out.finish();
}

} // namespace

std::string to_json(const RoundProfiler& profiler) { return report(profiler, false); }
std::string to_csv(const RoundProfiler& profiler) { return report(profiler, true); }

} // namespace spec_draft
