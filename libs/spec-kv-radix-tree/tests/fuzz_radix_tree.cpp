#include "spec_kv/spec_session.hpp"

#include <algorithm>
#include <array>
#include <cstdlib>
#include <iostream>
#include <iterator>
#include <map>
#include <memory>
#include <random>
#include <source_location>
#include <vector>

namespace {

using namespace spec_kv;
using Tokens = std::vector<std::uint32_t>;
constexpr std::size_t capacity = 18, width = 3, limit = 18, slots = 5;
constexpr std::uint32_t seed = 0xC0FFEE12U;
std::size_t step = 0;
std::mt19937 rng(seed);

void expect(bool ok, std::source_location where = std::source_location::current()) {
    if (!ok) {
        std::cerr << "Mismatch at step " << step << ", seed " << seed << ", line "
                  << where.line() << '\n';
        std::abort();
    }
}

std::size_t pick(std::size_t n) {
    return static_cast<std::size_t>(rng()) % n;
}

Tokens random_tokens(std::size_t count) {
    Tokens result(count);
    for (auto& token : result) {
        token = static_cast<std::uint32_t>(pick(5));
    }
    return result;
}

std::size_t chunks(std::size_t count) {
    return (count + width - 1U) / width;
}

// Page identity and lifetime come from shared_ptr, independently of pool IDs.
// The cache contains complete paths to page endpoints. There are no trie nodes
// or linked queues here. Recency is a timestamp and eviction is a linear scan.
struct Frame {
    static inline std::size_t live = 0, clock = 0;
    std::size_t stamp = 0, pins = 0;
    Frame() { ++live; }
    ~Frame() { --live; }
    void touch() { stamp = ++clock; }
};

using Ref = std::shared_ptr<Frame>;
using Cache = std::map<Tokens, Ref>;

bool starts_with(const Tokens& path, const Tokens& prefix) {
    return path.size() >= prefix.size() && std::equal(prefix.begin(), prefix.end(), path.begin());
}

struct Forest {
    Cache paths;
    std::size_t hits = 0;

    bool leaf(Cache::const_iterator it) const {
        const auto next = std::next(it);
        return next == paths.end() || !starts_with(next->first, it->first);
    }

    std::size_t longest(const Tokens& query) const {
        std::size_t best = 0;
        for (const auto& [key, frame] : paths) {
            std::size_t n = 0;
            while (n < query.size() && n < key.size() && query[n] == key[n]) {
                ++n;
            }
            best = std::max(best, n);
        }
        return best;
    }

    std::size_t match(const Tokens& query) {
        const auto n = longest(query);
        hits += n;
        if (n != 0) {
            Tokens key(query.begin(), query.begin() + static_cast<Tokens::difference_type>(n));
            paths.lower_bound(key)->second->touch();
        }
        return n;
    }

    bool contains(const Ref& page) const {
        return std::any_of(paths.begin(), paths.end(), [&](const auto& item) {
            return item.second == page;
        });
    }

    bool insert(const Tokens& input, const std::vector<Ref>& sources = {}) {
        const auto n = longest(input);
        if (n == input.size()) {
            if (n != 0) {
                paths.lower_bound(input)->second->touch();
            }
            return true;
        }
        Tokens prefix(input.begin(), input.begin() + static_cast<Tokens::difference_type>(n));
        auto old = paths.find(prefix);
        const auto first = n / width;
        const bool extend = n % width != 0 && old != paths.end() &&
            ((leaf(old) && old->second.use_count() == 1 && old->second->pins == 0) ||
             (!sources.empty() && sources[first] == old->second));
        std::size_t extra = 0;
        for (auto i = first; i < chunks(input.size()); ++i) {
            if ((i != first || !extend) && (sources.empty() || contains(sources[i]))) {
                ++extra;
            }
        }
        if (Frame::live + extra > capacity) {
            return false;
        }
        for (auto i = first; i < chunks(input.size()); ++i) {
            Ref page;
            if (i == first && extend) {
                page = old->second;
                paths.erase(old);
            } else if (!sources.empty() && !contains(sources[i])) {
                page = sources[i];
            } else {
                page = std::make_shared<Frame>();
            }
            const auto end = std::min((i + 1U) * width, input.size());
            prefix.assign(input.begin(), input.begin() + static_cast<Tokens::difference_type>(end));
            page->touch();
            paths.emplace(prefix, std::move(page));
        }
        return true;
    }

    bool evict_one(Tokens& victim) {
        auto oldest = paths.end();
        for (auto it = paths.begin(); it != paths.end(); ++it) {
            if (leaf(it) && it->second.use_count() == 1 && it->second->pins == 0 &&
                (oldest == paths.end() || it->second->stamp < oldest->second->stamp)) {
                oldest = it;
            }
        }
        if (oldest == paths.end()) {
            return false;
        }
        victim = oldest->first;
        paths.erase(oldest);
        for (auto it = paths.begin(); it != paths.end(); ++it) {
            if (starts_with(victim, it->first) && leaf(it)) {
                it->second->touch();
            }
        }
        return true;
    }

    Cache::iterator sample() {
        return std::next(paths.begin(), static_cast<Cache::difference_type>(pick(paths.size())));
    }

    Tokens query() {
        if (paths.empty() || pick(3) == 0) {
            return random_tokens(pick(10));
        }
        auto key = sample()->first;
        if (pick(4) != 0) {
            key.resize(pick(key.size() + 1U));
            const auto suffix = random_tokens(pick(6));
            key.insert(key.end(), suffix.begin(), suffix.end());
            if (key.size() > limit) {
                key.resize(limit);
            }
        }
        return key;
    }

    TreeStats stats() const {
        TreeStats result{};
        result.free_pages = capacity - Frame::live;
        result.pinned_pages = Frame::live;
        for (auto it = paths.begin(); it != paths.end(); ++it) {
            const bool held = it->second.use_count() > 1 || it->second->pins != 0;
            if (!held) {
                --result.pinned_pages;
            }
            if (leaf(it)) {
                ++result.branch_count;
                result.max_depth = std::max(result.max_depth, it->first.size());
                if (!held) {
                    ++result.evictable_pages;
                }
            }
        }
        return result;
    }
};

struct Branch {
    bool active = false;
    Tokens tokens;
    std::vector<Ref> pages;
    std::size_t pending = 0;
    Ref original_tail;

    void clear() {
        if (original_tail) {
            original_tail->touch();
        }
        for (const auto& page : pages) {
            page->touch();
        }
        *this = Branch{};
    }

    std::size_t attach(Forest& forest, Tokens key) {
        clear();
        active = true;
        key.resize(forest.match(key));
        tokens = key;
        while (!key.empty()) {
            pages.push_back(forest.paths.lower_bound(key)->second);
            key.resize((key.size() - 1U) / width * width);
        }
        std::reverse(pages.begin(), pages.end());
        return tokens.size();
    }

    bool append(const Tokens& suffix, bool draft) {
        if (pending != 0 || (draft && !active) || tokens.size() + suffix.size() > limit) {
            return false;
        }
        const auto count = chunks(tokens.size() + suffix.size());
        const bool copy = tokens.size() % width != 0 && pages.back().use_count() > 1;
        if (Frame::live + count - pages.size() + (copy ? 1U : 0U) > capacity) {
            return false;
        }
        if (copy) {
            if (draft) {
                original_tail = pages.back();
            } else {
                pages.back()->touch();
            }
            pages.back() = std::make_shared<Frame>();
        }
        while (pages.size() < count) {
            pages.push_back(std::make_shared<Frame>());
        }
        tokens.insert(tokens.end(), suffix.begin(), suffix.end());
        pending = draft ? suffix.size() : 0;
        active = true;
        return true;
    }

    bool rollback(std::size_t target) {
        if (!active || target > tokens.size()) {
            return false;
        }
        const auto base = tokens.size() - pending;
        if (target <= base && original_tail) {
            pages[base / width]->touch();
            pages[base / width] = std::move(original_tail);
        }
        pending = target > base ? target - base : 0;
        while (pages.size() > chunks(target)) {
            pages.back()->touch();
            pages.pop_back();
        }
        tokens.resize(target);
        return true;
    }

    bool verify(std::size_t accepted) {
        if (pending == 0 || accepted > pending) {
            return false;
        }
        rollback(tokens.size() - pending + accepted);
        pending = 0;
        if (original_tail) {
            original_tail->touch();
            original_tail.reset();
        }
        return true;
    }
};

void run() {
    PagePool pool(capacity, width);
    RadixTree tree(pool, 1U + capacity * width);
    std::array<std::unique_ptr<SpecSession>, slots> sessions;
    for (auto& session : sessions) {
        session = std::make_unique<SpecSession>(pool, tree, limit);
    }
    Forest forest;
    std::array<Branch, slots> branches;
    std::size_t forks = 0, commits = 0, evictions = 0, resets = 0, exhausted = 0;
    for (step = 0; step < 100000; ++step) {
        const auto i = pick(slots);
        auto& model = branches[i];
        auto& actual = *sessions[i];
        const auto op = pick(100);
        if (op < 19) {
            const auto key = forest.query();
            const bool ok = forest.insert(key);
            expect(tree.insert(key) == ok);
            if (!ok) {
                ++exhausted;
            }
        } else if (op < 28) {
            const auto key = forest.query();
            const auto n = model.attach(forest, key);
            expect(actual.attach_prefix(key) == n);
        } else if (op < 37) {
            const auto j = pick(slots);
            const bool ok = !model.active && branches[j].active && branches[j].pending == 0;
            if (ok) {
                model = branches[j];
                ++forks;
            }
            expect(actual.fork_from(*sessions[j]) == ok);
        } else if (op < 54) {
            const bool draft = op >= 43;
            const auto suffix = random_tokens(1U + pick(6));
            const bool ok = model.append(suffix, draft);
            expect((draft ? actual.begin_spec_step(suffix) : actual.append_confirmed(suffix)) == ok);
        } else if (op < 62) {
            const auto accepted = pick(model.pending + 2U);
            const bool ok = model.verify(accepted);
            expect(actual.commit_spec_step(accepted) == ok);
            if (ok) {
                ++commits;
            }
        } else if (op < 69) {
            const auto n = pick(model.tokens.size() + 2U);
            const bool ok = model.rollback(n);
            expect(actual.rollback_to(n) == ok);
        } else if (op < 75) {
            const bool ok = model.active && model.pending == 0 && forest.insert(model.tokens, model.pages);
            if (ok) {
                model.clear();
            }
            expect(actual.park_to_tree() == ok);
        } else if (op < 80) {
            model.clear();
            actual.clear();
        } else if (op < 89 && !forest.paths.empty()) {
            auto it = forest.sample();
            const auto page = tree.page_for_prefix(it->first, chunks(it->first.size()) - 1U);
            expect(page != kInvalidPage);
            if (it->second->pins == 0 && pick(4) != 0) {
                ++it->second->pins;
                expect(tree.pin_page(page));
            } else {
                const bool ok = it->second->pins != 0;
                if (ok) {
                    --it->second->pins;
                    it->second->touch();
                }
                expect(tree.unpin_page(page) == ok);
            }
        } else if (op < 99) {
            const auto n = 1U + pick(3);
            for (std::size_t j = 0; j < n; ++j) {
                Tokens victim;
                const bool ok = forest.evict_one(victim);
                expect(pool.evict_one() == ok);
                if (!ok) {
                    break;
                }
                expect(tree.page_for_prefix(victim, chunks(victim.size()) - 1U) == kInvalidPage);
                ++evictions;
            }
        } else {
            if (pick(4) == 0) {
                for (std::size_t j = 0; j < slots; ++j) {
                    branches[j].clear();
                    sessions[j]->clear();
                }
                for (auto& [key, page] : forest.paths) {
                    if (page->pins != 0) {
                        expect(tree.unpin_page(tree.page_for_prefix(key, chunks(key.size()) - 1U)));
                        page->pins = 0;
                    }
                }
            }
            const bool ok = forest.stats().pinned_pages == 0;
            if (ok) {
                forest = Forest{};
                ++resets;
            }
            expect(tree.reset() == ok);
        }

        const auto query = forest.query();
        const auto n = forest.match(query);
        const auto match = tree.match_prefix(query);
        expect(match.matched_tokens == n && match.page_count == chunks(n) &&
               match.complete == (n == query.size()));
        const auto want = forest.stats();
        const auto got = tree.stats();
        expect(tree.page_count() == forest.paths.size() && got.total_pages == capacity);
        expect(got.free_pages == want.free_pages && got.pinned_pages == want.pinned_pages);
        expect(got.evictable_pages == want.evictable_pages && got.branch_count == want.branch_count);
        expect(got.max_depth == want.max_depth && got.prefix_hit_tokens == forest.hits);
        std::size_t active = 0;
        for (std::size_t j = 0; j < slots; ++j) {
            const auto& expected = branches[j];
            if (expected.active) {
                ++active;
            }
            expect(sessions[j]->active() == expected.active && sessions[j]->draft_count() == expected.pending);
            expect(std::ranges::equal(sessions[j]->logical_tokens(), expected.tokens));
            expect(sessions[j]->page_count() == expected.pages.size());
        }
        expect(got.active_branches == active);
        if (step % 32U == 0) {
            expect(tree.verify_invariants());
            for (const auto& [key, page] : forest.paths) {
                const auto id = tree.page_for_prefix(key, chunks(key.size()) - 1U);
                expect(id != kInvalidPage && pool.pin_count(id) == page->pins);
                expect(pool.ref_count(id) == static_cast<std::size_t>(page.use_count()));
            }
        }
    }
    expect(tree.verify_invariants() && forks && commits && evictions && exhausted && resets);
    std::cout << "steps=" << step << " seed=" << seed << " forks=" << forks << " commits=" << commits
              << " evictions=" << evictions << " exhaustion=" << exhausted << " resets=" << resets << '\n';
}

}  // namespace

int main() {
    run();
}
