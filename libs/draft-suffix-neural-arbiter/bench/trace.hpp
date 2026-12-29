#pragma once

#include <dsna/arbiter.hpp>

#include <array>
#include <cstdlib>
#include <string_view>
#include <vector>

namespace bench {

using dsna::Token;
using Trace = std::vector<Token>;
constexpr std::size_t vocabulary = 256;
constexpr Token code_start = 128;
constexpr std::size_t k = 7;

struct Random {
    std::uint32_t state;

    std::uint32_t next() {
        state = state * 1664525u + 1013904223u;
        return state >> 8;
    }
};

// Each row supplies one word in a generated sentence. The three-word
// dependency gives a contextual predictor information beyond the last pair.
constexpr std::string_view words[8][16] = {
    {"Ana","Jay","Ben","Mia","Ali","Lee","Jo","Bo","Em","Cal","Kai","Sam","Tess","Rae","Max","Pia"},
    {"saw","found","drew","sketched","noticed","studied","counted","passed","watched","described",
     "filmed","remembered","painted","observed","pictured","spotted"},
    {"red","golden","bright","yellow","white","dark","tiny","blue","pale","wild","black","silver",
     "colorful","green","orange","grey"},
    {"birds","flowers","leaves","trees","foxes","roses","clouds","rocks","vines","grasses","bees",
     "butterflies","fish","ducks","feathers","herons"},
    {"near","beside","along","by","behind","above","around","past","beyond","alongside","below",
     "across","opposite","outside","over","under"},
    {"quiet","old","distant","shaded","hidden","empty","windy","sunny","narrow","open","misty",
     "silent","remote","lonely","familiar","nearby"},
    {"trails","gardens","parks","rivers","valleys","fields","hills","roads","farms","bridges","paths",
     "lakes","islands","beaches","woods","forests"},
    {"today.","yesterday.","once.","again.","earlier.","recently.","often.","sometimes.","daily.",
     "briefly.","later.","outside.","first.","there.","too.","instead."}
};

class Generator {
public:
    explicit Generator(std::uint32_t seed) : rng_{seed} {}

    Trace make(int blocks, int sentences) {
        Trace trace;
        for (int b = 0; b < blocks; ++b) {
            for (int edit = 0; edit < 4; ++edit) {
                code(trace);
            }
            for (int i = 0; i < sentences; ++i) {
                for (Token stage = 0; stage < std::size(words); ++stage) {
                    const auto choice = stage == 0 || rng_.next() % 40 == 0
                        ? rng_.next() % 16 : trace[trace.size() - 3] % 16;
                    trace.push_back(stage * 16 + choice);
                }
            }
        }
        return trace;
    }

private:
    void code(Trace& trace) {
        constexpr std::string_view source =
            "void NAME ( Grid & dst , const Grid & src , float scale ) { "
            "for ( int y = 0 ; y < src . height ; ++ y ) { "
            "for ( int x = 0 ; x < src . width ; ++ x ) { "
            "const int i = y * src . width + x ; "
            "dst [ i ] = src [ i ] OP scale + OFFSET ; } } }";
        constexpr std::string_view names[]{"paint", "update", "copy", "transform"};
        constexpr std::string_view ops[]{"+", "-", "*", "/"};
        constexpr std::string_view offsets[]{"0.1", "0.5", "1.0", "2.0"};
        auto rest = source;
        while (!rest.empty()) {
            const auto end = rest.find(' ');
            auto word = rest.substr(0, end);
            if (word == "NAME") word = names[rng_.next() % 4];
            if (word == "OP") word = ops[rng_.next() % 4];
            if (word == "OFFSET") word = offsets[rng_.next() % 4];
            Token id = code_start;
            while (id < vocabulary && !dictionary_[id].empty() && dictionary_[id] != word) {
                ++id;
            }
            if (id == vocabulary) std::abort();
            dictionary_[id] = word;
            trace.push_back(id);
            if (end == rest.npos) break;
            rest.remove_prefix(end + 1);
        }
    }

    Random rng_;
    std::array<std::string_view, vocabulary> dictionary_{};
};

struct Context {
    Token third = 255;
    Token second = 255;
    Token last = 255;

    void push(Token token) noexcept {
        third = second;
        second = last;
        last = token;
    }
};

// A feed-forward draft with fixed input embeddings, ReLU hidden units and
// a learned classification layer. No target tokens are available at inference.
class Network {
    static constexpr std::size_t width = 48;
    using Row = std::array<float, width>;
    std::array<Row, vocabulary> previous_{};
    std::array<Row, vocabulary> delayed_{};
    std::array<Row, vocabulary> output_{};
    std::array<double, vocabulary> hints_{};

    Row hidden(Context context) const noexcept {
        const auto last = context.last < code_start ? context.last / 16 : context.last;
        const auto cue = context.third < code_start ? context.third % 16 : context.third;
        Row h{};
        for (std::size_t i = 0; i < width; ++i) {
            h[i] = std::max(0.0f, previous_[last][i] + delayed_[cue][i]);
        }
        return h;
    }

    Token predict(const Row& h) const noexcept {
        float best = -1e30f;
        Token token = 0;
        for (Token t = 0; t < vocabulary; ++t) {
            float score = 0;
            for (std::size_t j = 0; j < width; ++j) {
                score += output_[t][j] * h[j];
            }
            if (score > best) {
                best = score;
                token = t;
            }
        }
        return token;
    }

public:
    Network(const Trace& train, const Trace& validation) {
        Random rng{9123};
        for (std::size_t i = 0; i < vocabulary; ++i) {
            for (std::size_t j = 0; j < width; ++j) {
                previous_[i][j] = static_cast<float>(rng.next() % 5) - 2;
                delayed_[i][j] = static_cast<float>(rng.next() % 5) - 2;
            }
        }
        for (int epoch = 0; epoch < 6; ++epoch) {
            Context context;
            for (const Token truth : train) {
                const auto h = hidden(context);
                const auto guess = predict(h);
                if (guess != truth) {
                    for (std::size_t j = 0; j < width; ++j) {
                        output_[truth][j] += h[j];
                        output_[guess][j] -= h[j];
                    }
                }
                context.push(truth);
            }
        }
        Context context;
        std::array<double, vocabulary> counts{};
        for (const Token truth : validation) {
            ++counts[context.last];
            hints_[context.last] += predict(hidden(context)) == truth ? 1 : 0;
            context.push(truth);
        }
        for (std::size_t i = 0; i < vocabulary; ++i) {
            hints_[i] = (hints_[i] + 1) / (counts[i] + 2);
        }
    }

    double confidence(Context context) const noexcept { return hints_[context.last]; }
    Token next(Context context) const noexcept { return predict(hidden(context)); }
};

struct Draft final : dsna::DraftSource {
    explicit Draft(const Network& model) : network(model) {}
    const Network& network;
    Context context;

    std::size_t generate(std::span<const Token> prefix,
                         std::span<Token> output) noexcept override {
        auto speculative = context;
        for (const auto token : prefix) speculative.push(token);
        for (auto& token : output) {
            token = network.next(speculative);
            speculative.push(token);
        }
        return output.size();
    }
};

} // namespace bench
