#include "moe/io.hpp"
#include "internal.hpp"

#include <algorithm>
#include <stdexcept>

namespace moe {
namespace {

constexpr std::string_view header = "layer,expert,precision,tier";
constexpr std::array<std::string_view, 3> names{"P_high", "P_mid", "P_low"};
constexpr std::string_view letters = "HML";

std::string position(std::size_t layer, std::size_t expert) {
    return std::to_string(layer) + "," + std::to_string(expert) + ",";
}

class Reader {
public:
    explicit Reader(std::string_view input) : rest(input) {}
    void whitespace() {
        rest.remove_prefix(std::min(rest.size(), rest.find_first_not_of(" \n\t\r")));
    }
    bool consume(std::string_view token) {
        if (!rest.starts_with(token)) {
            return false;
        }
        rest.remove_prefix(token.size());
        return true;
    }
    void expect(std::string_view token) {
        if (!consume(token)) {
            throw std::invalid_argument("unexpected plan token");
        }
    }
    void json(std::string_view token) {
        whitespace();
        expect(token);
    }
    void newline() {
        consume("\r");
        expect("\n");
    }
    void finish() const {
        if (!rest.empty()) {
            throw std::invalid_argument("trailing plan data");
        }
    }
private:
    std::string_view rest;
};

Assignment read_assignment(Reader& input, bool json) {
    std::size_t p = 0;
    while (p < names.size() && !input.consume(json ? letters.substr(p, 1) : names[p])) {
        ++p;
    }
    if (p == names.size()) {
        throw std::invalid_argument("unknown precision");
    }
    if (!json) {
        input.expect(",");
    }
    const bool fast = input.consume(json ? "F" : "FastTier");
    if (!fast) {
        input.expect(json ? "H" : "HostTier");
    }
    return {static_cast<Precision>(p), fast ? Tier::FastTier : Tier::HostTier};
}

} // namespace

std::string to_json(const Problem& problem, const Plan& plan) {
    evaluate(problem, plan);
    std::string output = "{\"layers\":[";
    std::size_t i = 0;
    for (const auto& layer : problem.layers) {
        if (i) {
            output += ',';
        }
        output += '[';
        for (std::size_t e = 0; e < layer.frequencies.size(); ++e) {
            if (e) {
                output += ',';
            }
            const auto a = plan.assignments[i++];
            output += '"';
            output += letters[detail::index(a.precision)];
            output += a.tier == Tier::FastTier ? 'F' : 'H';
            output += '"';
        }
        output += ']';
    }
    output += "]}";
    return output;
}

Plan from_json(const Problem& problem, std::string_view text) {
    Plan plan;
    plan.assignments.reserve(detail::inspect(problem).count);
    Reader input(text);
    input.json("{");
    input.json("\"layers\"");
    input.json(":");
    input.json("[");
    for (const auto& layer : problem.layers) {
        if (!plan.assignments.empty()) {
            input.json(",");
        }
        input.json("[");
        for (std::size_t e = 0; e < layer.frequencies.size(); ++e) {
            if (e) {
                input.json(",");
            }
            input.json("\"");
            plan.assignments.push_back(read_assignment(input, true));
            input.expect("\"");
        }
        input.json("]");
    }
    input.json("]");
    input.json("}");
    input.whitespace();
    input.finish();
    evaluate(problem, plan);
    return plan;
}

std::string to_csv(const Problem& problem, const Plan& plan) {
    evaluate(problem, plan);
    std::string output(header);
    output += '\n';
    std::size_t i = 0;
    for (std::size_t l = 0; l < problem.layers.size(); ++l) {
        for (std::size_t e = 0; e < problem.layers[l].frequencies.size(); ++e) {
            const auto a = plan.assignments[i++];
            output += position(l, e);
            output += names[detail::index(a.precision)];
            output += a.tier == Tier::FastTier ? ",FastTier\n" : ",HostTier\n";
        }
    }
    return output;
}

Plan from_csv(const Problem& problem, std::string_view text) {
    Plan plan;
    plan.assignments.reserve(detail::inspect(problem).count);
    Reader input(text);
    input.expect(header);
    input.newline();
    for (std::size_t l = 0; l < problem.layers.size(); ++l) {
        for (std::size_t e = 0; e < problem.layers[l].frequencies.size(); ++e) {
            input.expect(position(l, e));
            plan.assignments.push_back(read_assignment(input, false));
            input.newline();
        }
    }
    input.finish();
    evaluate(problem, plan);
    return plan;
}

std::vector<Change> diff(const Problem& problem, const Plan& before, const Plan& after) {
    evaluate(problem, before);
    evaluate(problem, after);
    std::vector<Change> changes;
    std::size_t i = 0;
    for (std::size_t l = 0; l < problem.layers.size(); ++l) {
        for (std::size_t e = 0; e < problem.layers[l].frequencies.size(); ++e, ++i) {
            if (before.assignments[i] != after.assignments[i]) {
                changes.push_back({l, e, before.assignments[i], after.assignments[i]});
            }
        }
    }
    return changes;
}

} // namespace moe
