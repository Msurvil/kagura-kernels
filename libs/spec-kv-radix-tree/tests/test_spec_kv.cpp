#include "spec_kv/spec_session.hpp"

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdlib>
#include <iostream>
#include <limits>
#include <source_location>
#include <stdexcept>
#include <vector>

namespace {

using namespace spec_kv;
using Tokens = std::vector<std::uint32_t>;
using View = std::span<const std::uint32_t>;

void check(bool passed, std::source_location location = std::source_location::current()) {
    if (!passed) {
        std::cerr << "Check failed in " << location.function_name() << " at line "
                  << location.line() << '\n';
        std::abort();
    }
}

template<class F>
void invalid_argument(F construct) {
    try {
        construct();
    } catch (const std::invalid_argument&) {
        return;
    }
    check(false);
}

void test_pool() {
    invalid_argument([] { PagePool bad(0, 1); });
    invalid_argument([] { PagePool bad(1, 0); });
    invalid_argument([] { PagePool bad(1, kMaxPageTokens + 1U); });
    PagePool pool(2, 2);
    invalid_argument([&] { RadixTree bad(pool, 0); });
    for (const auto id : {kInvalidPage, PageId{2}, PageId{0}}) {
        check(!pool.is_allocated(id) && !pool.retain_active(id) && !pool.release_active(id));
        check(!pool.retain_tree(id) && !pool.release_tree(id) && !pool.pin(id) && !pool.unpin(id));
        check(pool.read_token(id, 0) == 0 && !pool.write_token(id, 0, 1));
        check(!pool.copy_tokens(id, id, 0) && pool.ref_count(id) == 0);
        pool.touch(id);
    }
    const auto a = pool.allocate_active();
    const auto b = pool.allocate_tree();
    check(pool.allocate_active() == kInvalidPage && pool.allocate_tree() == kInvalidPage);
    check(pool.can_write_exclusive(a) && pool.write_token(a, 1, 7));
    check(!pool.write_token(a, 2, 7) && !pool.copy_tokens(b, a, 3));
    check(pool.copy_tokens(b, a, 2) && pool.read_token(b, 1) == 7);
    check(pool.retain_tree(b) && pool.verify_invariants() && pool.evictable_pages() == 0);
    check(pool.release_tree(b) && pool.evictable_pages() == 1 && !pool.evict_one());
    check(pool.pin(a) && pool.pin(a) && !pool.can_write_exclusive(a));
    check(!pool.write_token(a, 0, 1) && !pool.copy_tokens(a, b, 1));
    check(pool.release_active(a) && pool.audit_invariants().pinned_only_pages == 1);
    check(pool.unpin(a) && pool.unpin(a) && !pool.unpin(a));
    check(pool.release_tree(b) && !pool.release_tree(b) && pool.verify_invariants());
    {
        RadixTree tree(pool, 3);
        invalid_argument([&] { RadixTree duplicate(pool, 1); });
        invalid_argument([&] { SpecSession bad(pool, tree, 0); });
        PagePool other(2, 2);
        invalid_argument([&] { SpecSession bad(other, tree, 4); });
        check(tree.insert(Tokens{4, 5}));
    }
    check(pool.free_pages() == 2 && !pool.evict_one());
    RadixTree fresh(pool, 1);
    check(fresh.insert({}) && !fresh.insert(Tokens{1}) && fresh.verify_invariants());
}

void test_prefixes() {
    for (const auto size : {1U, 2U, 3U, 4U, 16U, 32U}) {
        PagePool pool(24, size);
        RadixTree tree(pool, 512);
        SpecSession session(pool, tree, 128);
        check(tree.match_prefix({}).complete && tree.stats().branch_count == 0);
        check(tree.page_for_prefix({}, 0) == kInvalidPage && tree.verify_invariants());
        Tokens input(size * 3U + 1U, 7U);
        input.front() = 0;
        input.back() = std::numeric_limits<std::uint32_t>::max();
        for (std::size_t i = 1; i <= input.size(); ++i) {
            const auto prefix = View(input).first(i);
            check(tree.insert(prefix) && tree.insert(prefix));
            check(tree.page_count() == 1U + (i - 1U) / size && tree.node_count() == i + 1U);
            check(tree.verify_invariants());
        }
        const auto topology = tree.export_dot();
        for (std::size_t i = 0; i <= input.size(); ++i) {
            auto miss = input;
            miss.resize(i);
            miss.push_back(9);
            const auto match = tree.match_prefix(miss);
            check(!match.complete && match.matched_tokens == i);
            check(match.page_count == (i + size - 1U) / size);
            check(session.attach_prefix(miss) == i && session.audit_invariants().ok);
            check(std::ranges::equal(session.logical_tokens(), View(input).first(i)));
            for (std::size_t j = 0; j < match.page_count; ++j) {
                check(session.physical_page_at(j) == tree.page_for_prefix(View(input).first(i), j));
            }
            check(tree.verify_invariants());
        }
        check(tree.export_dot() == topology && topology.find("n0 -> n1") != std::string::npos);
        check(tree.page_for_prefix(input, std::numeric_limits<std::size_t>::max()) == kInvalidPage);
        check(tree.page_for_prefix(Tokens{88}, 0) == kInvalidPage);
        check(session.physical_page_at(4) == kInvalidPage && session.page_tokens_at(4) == 0);
        std::array<PageId, 2> ids{kInvalidPage, kInvalidPage};
        std::array<std::size_t, 2> lengths{};
        const auto hits = tree.prefix_hit_tokens();
        check(tree.collect_match_pages(input, ids.data(), lengths.data(), 1).page_count == 4);
        check(tree.stats().prefix_hit_tokens == hits + input.size());
        check(ids[0] == session.physical_page_at(0) && lengths[0] == size);
        check(ids[1] == kInvalidPage && lengths[1] == 0);
        session.clear();
        check(tree.evict_cold(100) == 4 && tree.node_count() == 1 && tree.verify_invariants());
    }
}

void test_divergence_and_sources() {
    PagePool pool(12, 4);
    RadixTree tree(pool, 40);
    const Tokens a{1, 2, 3, 4, 5, 6, 7};
    const Tokens b{1, 2, 3, 4, 5, 8};
    const Tokens c{1, 2, 9};
    const Tokens d{99};
    check(tree.insert(a) && tree.insert(b) && tree.insert(c) && tree.insert(d));
    check(tree.page_for_prefix(a, 0) == tree.page_for_prefix(b, 0));
    check(tree.page_for_prefix(a, 1) != tree.page_for_prefix(b, 1));
    check(tree.page_for_prefix(a, 0) != tree.page_for_prefix(c, 0));
    check(tree.match_prefix(Tokens{1, 2, 3, 4, 5, 9}).matched_tokens == 5);
    check(tree.stats().branch_count == 4 && tree.stats().evictable_pages == 4);
    check(tree.stats().max_depth == 7 && tree.page_count() == 5);
    SpecSession first(pool, tree, 16);
    SpecSession second(pool, tree, 16);
    check(first.attach_prefix(a) == 7 && second.attach_prefix(b) == 6);
    check(pool.ref_count(first.physical_page_at(0)) == 3 && tree.stats().pinned_pages == 3);
    check(tree.verify_invariants() && !tree.reset());
    const auto shared = first.physical_page_at(0);
    check(pool.retain_active(shared) && !tree.verify_invariants());
    check(pool.release_active(shared) && tree.verify_invariants());
    check(pool.retain_tree(shared) && !tree.verify_invariants());
    check(pool.release_tree(shared) && tree.verify_invariants());
    check(first.park_to_tree() && second.park_to_tree());
    check(tree.reset() && tree.stats().prefix_hit_tokens == 0 && tree.verify_invariants());

    const auto id = pool.allocate_active();
    check(pool.write_token(id, 0, 99));
    const std::array<PageId, 1> source{id};
    const std::array<std::size_t, 1> length{1};
    check(!tree.insert_from_pages(d, source, {}));
    check(!tree.insert_from_pages(d, std::array{kInvalidPage}, length));
    check(!tree.insert_from_pages(d, source, std::array<std::size_t, 1>{5}));
    check(!tree.insert_from_pages(Tokens{2}, source, length));
    check(!tree.insert_from_pages(Tokens{99, 0, 0, 0, 99}, std::array{id, id},
                                  std::array<std::size_t, 2>{4, 1}));
    check(tree.node_count() == 1 && pool.ref_count(id) == 1);
    check(tree.insert_from_pages(d, source, length) && pool.ref_count(id) == 2);
    check(pool.release_active(id) && tree.page_for_prefix(d, 0) == id && tree.verify_invariants());
}

void test_speculation() {
    PagePool pool(16, 4);
    RadixTree tree(pool, 80);
    SpecSession parent(pool, tree, 32), a(pool, tree, 32), b(pool, tree, 32), c(pool, tree, 32);
    const Tokens base{1, 2, 3, 4, 5, 6};
    const Tokens draft{7, 8, 9, 10, 11, 12};
    check(!a.fork_from(parent) && !a.begin_spec_step(draft) && !a.rollback_to(0));
    check(parent.append_confirmed(base) && !parent.fork_from(parent));
    check(a.fork_from(parent) && b.fork_from(parent) && c.fork_from(parent));
    const auto tail = parent.physical_page_at(1);
    check(pool.active_ref_count(tail) == 4 && tree.stats().active_branches == 4);
    check(!pool.write_token(tail, 0, 0) && !pool.copy_tokens(tail, parent.physical_page_at(0), 1));
    check(!a.begin_spec_step({}) && !a.begin_spec_step(Tokens(9, 1)));
    check(a.begin_spec_step(draft) && b.begin_spec_step(draft) && c.begin_spec_step(draft));
    check(a.physical_page_at(1) != tail && b.physical_page_at(1) != a.physical_page_at(1));
    check(!a.park_to_tree() && !a.append_confirmed(base) && !a.begin_spec_step(draft));
    check(!a.commit_spec_step(7) && a.draft_count() == 6 && tree.verify_invariants());
    check(a.commit_spec_step(0) && a.physical_page_at(1) == tail);
    check(b.commit_spec_step(3, 777) && b.logical_tokens().back() == 777);
    check(c.commit_spec_step(6) && c.token_count() == 12 && !c.commit_spec_step(0));
    check(std::ranges::equal(parent.logical_tokens(), base) && std::ranges::equal(a.logical_tokens(), base));
    check(c.rollback_to(5) && !c.rollback_to(6) && c.begin_spec_step(draft));
    check(c.rollback_to(8) && c.draft_count() == 3 && !c.commit_spec_step(4));
    check(c.rollback_to(5) && !c.commit_spec_step(0) && c.draft_count() == 0);
    check(a.begin_spec_step(draft) && a.rollback_to(6) && a.physical_page_at(1) == tail);
    check(c.begin_spec_step(draft));
    const std::array branches{&parent, &a, &b, &c};
    check(!SpecSession::collapse(branches, 4) && !SpecSession::collapse(branches, 3));
    check(!SpecSession::collapse(std::array{&a, &a}, 0));
    check(!SpecSession::collapse(std::array<SpecSession*, 2>{&a, nullptr}, 0));
    PagePool other_pool(2, 4);
    RadixTree other_tree(other_pool, 10);
    SpecSession other(other_pool, other_tree, 10);
    check(!other.fork_from(a) && other.attach_prefix({}) == 0);
    check(!SpecSession::collapse(std::array{&a, &other}, 0) && tree.verify_invariants());
    check(SpecSession::collapse(branches, 2));
    check(tree.stats().active_branches == 1 && !pool.is_allocated(tail));
    check(!parent.active() && !a.active() && !c.active() && b.active());
    const Tokens winner{1, 2, 3, 4, 5, 6, 7, 8, 9, 777};
    check(std::ranges::equal(b.logical_tokens(), winner) && b.park_to_tree());
    check(tree.match_prefix(winner).complete && tree.verify_invariants());
    check(a.attach_prefix(base) == 6 && a.begin_spec_step(draft) && a.commit_spec_step(1, 43));
    check(a.park_to_tree() && tree.match_prefix(winner).complete && tree.stats().branch_count == 2);
    check(tree.verify_invariants());
}

void test_acceptance_boundaries() {
    for (const auto width : {1U, 2U, 3U, 8U, 32U}) {
        PagePool pool(48, width);
        RadixTree tree(pool, 96);
        SpecSession parent(pool, tree, 80), child(pool, tree, 80);
        const Tokens draft{1, 2, 3, 4, 5, 6, 7, 8};
        for (std::size_t base = 0; base <= 2U * width; ++base) {
            const Tokens confirmed(base, 12);
            check(parent.append_confirmed(confirmed));
            const auto initial = pool.free_pages();
            for (std::size_t accepted = 0; accepted <= draft.size(); ++accepted) {
                for (const bool bonus : {false, true}) {
                    check(child.fork_from(parent) && child.begin_spec_step(draft));
                    check(tree.verify_invariants());
                    check(child.commit_spec_step(accepted, bonus ? std::optional{0U} : std::nullopt));
                    Tokens expected = confirmed;
                    for (std::size_t i = 0; i < accepted; ++i) {
                        expected.push_back(draft[i]);
                    }
                    if (bonus) {
                        expected.push_back(0);
                    }
                    check(std::ranges::equal(child.logical_tokens(), expected));
                    check(std::ranges::equal(parent.logical_tokens(), confirmed));
                    check(tree.verify_invariants() && child.rollback_to(base));
                    child.clear();
                    check(pool.free_pages() == initial);
                }
            }
            parent.clear();
        }
    }
}

void test_pinned_partial_extension() {
    PagePool pool(2, 4);
    RadixTree tree(pool, 8);
    const Tokens prefix{3, 4};
    check(tree.insert(prefix));
    const auto id = tree.page_for_prefix(prefix, 0);
    check(!pool.write_token(id, 0, 5) && tree.pin_page(id));
    check(tree.insert(Tokens{3, 4, 5}) && pool.free_pages() == 0);
    check(tree.page_for_prefix(prefix, 0) == id && tree.verify_invariants());
    check(tree.evict_cold(2) == 1 && tree.match_prefix(prefix).complete);
    check(tree.unpin_page(id) && tree.reset());

    SpecSession source(pool, tree, 8), shorter(pool, tree, 8);
    check(source.append_confirmed(Tokens{9, 8, 7, 6}) && shorter.fork_from(source));
    check(shorter.rollback_to(2) && shorter.park_to_tree() && source.park_to_tree());
    check(tree.page_count() == 1 && tree.verify_invariants());
    check(tree.match_prefix(Tokens{9, 8, 7, 6}).complete);
}

void test_pressure_and_eviction() {
    PagePool pool(4, 2);
    RadixTree tree(pool, 9);
    const Tokens a{1, 2, 3, 4}, b{1, 2, 5, 6}, c{7, 8}, d{9, 10};
    check(tree.insert(a) && tree.insert(b) && tree.insert(c));
    const auto pinned = tree.page_for_prefix(b, 1);
    check(tree.pin_page(pinned) && !tree.pin_page(kInvalidPage));
    check(tree.match_prefix(a).complete && tree.stats().evictable_pages == 2);
    const auto before = tree.export_dot();
    check(!tree.insert(d) && tree.export_dot() == before && tree.verify_invariants());
    check(tree.evict_cold(0) == 0 && pool.evict_one());
    check(tree.match_prefix(c).matched_tokens == 0 && tree.insert(d));
    check(tree.evict_cold(8) == 2 && tree.stats().branch_count == 1);
    check(tree.match_prefix(a).matched_tokens == 2 && tree.match_prefix(b).complete);
    check(tree.unpin_page(pinned) && !tree.unpin_page(pinned) && tree.evict_cold(1) == 1);
    check(tree.stats().max_depth == 2 && tree.stats().evictable_pages == 1);
    check(tree.evict_cold(1) == 1 && tree.node_count() == 1 && tree.verify_invariants());
    // Recycle non-terminal slots while a higher numbered sibling is live.
    check(tree.insert(a) && tree.insert(b) && tree.evict_cold(1) == 1);
    check(tree.insert(d) && tree.match_prefix(b).complete && tree.verify_invariants());
    check(tree.reset());
    check(tree.insert(a) && tree.pin_page(tree.page_for_prefix(a, 0)));
    check(tree.evict_cold(4) == 1 && tree.verify_invariants());
    check(tree.unpin_page(tree.page_for_prefix(View(a).first(2), 0)) && tree.reset());

    PagePool small(2, 4);
    RadixTree cache(small, 32);
    SpecSession session(small, cache, 16);
    check(cache.insert(Tokens{1, 2}) && session.attach_prefix(Tokens{1, 2}) == 2);
    check(session.begin_spec_step(Tokens{3, 4}) && small.free_pages() == 0);
    check(!session.commit_spec_step(2, 5) && session.draft_count() == 2);
    check(session.commit_spec_step(1, 9) && session.logical_tokens().back() == 9);
    check(!session.append_confirmed(Tokens{3}) && cache.verify_invariants());
    check(cache.evict_cold(1) == 1 && session.append_confirmed(Tokens{3}));
    check(session.begin_spec_step(Tokens{4, 5, 6}) && session.commit_spec_step(0, 99));
    check(session.logical_tokens().back() == 99 && session.park_to_tree());
    check(cache.reset() && !cache.insert(Tokens(9, 1)) && cache.node_count() == 1);
    check(small.free_pages() == 2 && cache.verify_invariants());
    SpecSession tiny(small, cache, 3);
    check(tiny.append_confirmed(Tokens{1}) && tiny.begin_spec_step(Tokens{2, 3}));
    check(!tiny.commit_spec_step(2, 4) && tiny.commit_spec_step(2));
    check(!tiny.append_confirmed(Tokens{4}) && tiny.park_to_tree());
    check(cache.insert(Tokens{1, 2, 3, 4}) && tiny.attach_prefix(Tokens{1, 2, 3, 4}) == SpecSession::kFailure);
    check(cache.verify_invariants());

    PagePool many(8, 1);
    RadixTree limited(many, 3);
    check(!limited.insert(a) && limited.node_count() == 1 && limited.verify_invariants());
    SpecSession owner(many, limited, 8);
    check(owner.append_confirmed(a) && !owner.park_to_tree() && owner.active());
    check(limited.verify_invariants());
}

}  // namespace

int main() {
    test_pool();
    test_prefixes();
    test_divergence_and_sources();
    test_speculation();
    test_acceptance_boundaries();
    test_pinned_partial_extension();
    test_pressure_and_eviction();
    std::cout << "Unit tests passed\n";
}
