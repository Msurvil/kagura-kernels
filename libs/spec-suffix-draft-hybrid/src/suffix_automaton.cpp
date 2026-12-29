#include "spec_suffix/suffix_automaton.hpp"

#include "occurrence_index.hpp"
#include "transition_table.hpp"

#include <algorithm>
#include <cassert>
#include <stdexcept>

namespace spec_suffix {

struct SuffixAutomaton::Impl {
    using Id = std::uint32_t;

    struct State {
        Id length;
        Id link;
        Id first_end; // exclusive
        Id edges;
    };

    explicit Impl(std::size_t capacity)
        : limit(capacity), tokens(std::make_unique_for_overwrite<Token[]>(limit)),
          states(std::make_unique_for_overwrite<State[]>(2 * limit)), edges(limit), counts(limit) {
        reset();
    }

    void reset() noexcept {
        size = 0;
        last = 0;
        used = 1;
        states[0] = {};
        edges.reset();
        counts.reset();
    }

    Id add_state(State state) noexcept {
        assert(used < 2 * limit);
        states[used] = state;
        return used++;
    }

    // Find the suffix link of a newly appended prefix. If a transition
    // skips a length boundary, split that state and its link-tree interval.
    Id build_link(Token token, Id current) noexcept {
        Id p = last;
        Id edge = edges.find(states[p].edges, token);
        while (!edge) {
            edges.insert(states[p].edges, token, current);
            if (p == 0) {
                return 0;
            }
            p = states[p].link;
            edge = edges.find(states[p].edges, token);
        }

        const Id q = edges.target(edge);
        const Id length = states[p].length + 1;
        if (length == states[q].length) {
            return q;
        }

        const Id clone = add_state({length, states[q].link, states[q].first_end,
                                    edges.copy(states[q].edges)});
        counts.wrap(clone, q);
        states[q].link = clone;
        while (edge && edges.target(edge) == q) {
            edges.redirect(edge, clone);
            if (p == 0) {
                break;
            }
            p = states[p].link;
            edge = edges.find(states[p].edges, token);
        }
        return clone;
    }

    void extend(Token token) noexcept {
        if (size == limit) {
            reset();
        }
        // A position becomes draftable precisely when its follower arrives.
        if (size) {
            const Id current = add_state({size, 0, size, 0});
            states[current].link = build_link(tokens[size - 1], current);
            counts.add_leaf(current, states[current].link);
            last = current;
        }
        tokens[size++] = token;
    }

    [[nodiscard]] SuffixMatch query(std::span<const Token> context,
                                    std::size_t max_tokens) const noexcept {
        Id state = 0;
        Id length = 0;
        for (const Token token : context) {
            Id edge = edges.find(states[state].edges, token);
            while (!edge && state) {
                state = states[state].link;
                length = states[state].length;
                edge = edges.find(states[state].edges, token);
            }
            if (edge) {
                state = edges.target(edge);
                ++length;
            }
        }
        if (!state) {
            return {};
        }
        const Id end = states[state].first_end;
        const auto count = (std::min)(max_tokens, std::size_t{size - end});
        return {length, counts.count(state), {tokens.get() + end, count}};
    }

    std::size_t limit;
    std::unique_ptr<Token[]> tokens;
    std::unique_ptr<State[]> states;
    detail::TransitionTable edges;
    detail::OccurrenceIndex counts;
    Id size{};
    Id used{};
    Id last{};
};

SuffixAutomaton::SuffixAutomaton(std::size_t capacity) {
    if (!capacity || capacity > max_capacity) {
        throw std::invalid_argument("capacity must be between 1 and 2^28 tokens");
    }
    impl_ = std::make_unique<Impl>(capacity);
}

SuffixAutomaton::~SuffixAutomaton() = default;

void SuffixAutomaton::extend(Token token) noexcept { impl_->extend(token); }
void SuffixAutomaton::reset() noexcept { impl_->reset(); }

SuffixMatch SuffixAutomaton::query(std::span<const Token> context,
                                   std::size_t max_tokens) const noexcept {
    return impl_->query(context, max_tokens);
}

std::span<const Token> SuffixAutomaton::history() const noexcept {
    return {impl_->tokens.get(), impl_->size};
}

std::size_t SuffixAutomaton::capacity() const noexcept { return impl_->limit; }
std::size_t SuffixAutomaton::state_count() const noexcept { return impl_->used; }

std::size_t SuffixAutomaton::storage_bytes() const noexcept {
    return sizeof(Impl) + impl_->limit * (sizeof(Token) + 2 * sizeof(Impl::State)) +
           impl_->edges.storage_bytes() + impl_->counts.storage_bytes();
}

} // namespace spec_suffix
