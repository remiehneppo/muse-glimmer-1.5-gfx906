#include "catalog.hpp"
#include <array>
#include <cassert>
#include <cstddef>
#include <cstdint>
#include <span>
#include <string_view>

using namespace muse;

static_assert(catalog.size() == 8);
static_assert(catalog[0].id == "gemv.meta.v1");

namespace {
constexpr Request aligned(Request req) {
    req.codes = req.params = req.a = req.sums = req.out = 16;
    return req;
}
constexpr std::array<Request, 5> m1_shapes{{
    {1, 8704, 6656}, {1, 6656, 4096}, {1, 39936, 6656}, {1, 6656, 19968}, {1, 202048, 6656},
}};

void expect_rejected(const Request &req) {
    for (const auto &k : catalog)
        assert(!compatible(k, req) && resolve(k.id, req) == nullptr);
    assert(resolve("", req) == nullptr && resolve("unknown", req) == nullptr);
}

void check_valid_catalog() {
    assert(valid_catalog(catalog));
    assert(!valid_catalog({}));
    assert(!valid_catalog(std::span{catalog}.first(catalog.size() - 1)));
    assert(!valid_catalog(std::span{catalog}.subspan(1)));
    for (std::size_t i = 0; i < catalog.size(); ++i) {
        assert(!catalog[i].id.empty());
        for (std::size_t j = i + 1; j < catalog.size(); ++j)
            assert(catalog[i].id != catalog[j].id);
        auto missing = catalog;
        for (std::size_t j = i; j + 1 < missing.size(); ++j)
            missing[j] = missing[j + 1];
        assert(!valid_catalog(std::span{missing}.first(catalog.size() - 1)));
    }
    auto forged = catalog;
    forged[4].alignment = 4;
    assert(!valid_catalog(forged));
    assert(!compatible(forged[4], aligned(m1_shapes[0])));
    auto dup_meta = catalog;
    dup_meta[1].id = dup_meta[0].id;
    assert(!valid_catalog(dup_meta));
    auto dup_tail = catalog;
    dup_tail[7].id = dup_tail[3].id;
    assert(!valid_catalog(dup_tail));
}

void check_shapes_and_descriptors() {
    for (auto req : m1_shapes) {
        req = aligned(req);
        for (const auto &k : catalog)
            assert(compatible(k, req) && resolve(k.id, req) == &k);
        assert(resolve("", req) == &catalog[0] && resolve("unknown", req) == &catalog[0]);
    }
    constexpr std::array<Request, 7> bad_shapes{{
        {0, 8704, 6656}, {2, 8704, 6656}, {1, 8704, 4096}, {1, 6656, 6656},
        {1, 8720, 6656}, {1, 8704, 6912}, {1, 0, 6656},
    }};
    for (const auto &req : bad_shapes)
        expect_rejected(aligned(req));
    for (std::string_view layout : {"", "mi50-v2", "mi50-v1-lanes32"})
        expect_rejected(aligned({1, 8704, 6656, layout}));
    for (std::string_view dtype : {"", "w4a8-f16", "w4a16-f32"})
        expect_rejected(aligned({1, 8704, 6656, "mi50-v1", dtype}));
}

void check_alignment() {
    bool seen4 = false, seen8 = false, seen16 = false;
    for (const auto &k : catalog) {
        seen4 |= k.alignment == 4;
        seen8 |= k.alignment == 8;
        seen16 |= k.alignment == 16;
        assert(k.alignment == 4 || k.alignment == 8 || k.alignment == 16);
    }
    assert(seen4 && seen8 && seen16);

    for (std::uintptr_t codes : std::array<std::uintptr_t, 10>{0, 1, 2, 3, 4, 6, 8, 12, 16, 24}) {
        Request req = aligned({1, 8704, 6656});
        req.codes = codes;
        for (const auto &k : catalog) {
            bool ok = codes != 0 && codes % k.alignment == 0;
            assert(compatible(k, req) == ok);
            assert(resolve(k.id, req) == (ok ? &k : nullptr));
        }
        const Kernel *fallback = compatible(catalog[0], req) ? &catalog[0] : nullptr;
        assert(resolve("", req) == fallback && resolve("unknown", req) == fallback);
    }

    constexpr std::array<std::uintptr_t Request::*, 4> ptrs{
        &Request::params, &Request::a, &Request::sums, &Request::out};
    for (auto field : ptrs) {
        for (std::uintptr_t addr : std::array<std::uintptr_t, 4>{4, 8, 12, 16}) {
            Request req = aligned({1, 8704, 6656});
            req.*field = addr;
            for (const auto &k : catalog)
                assert(compatible(k, req) && resolve(k.id, req) == &k);
        }
        for (std::uintptr_t addr : std::array<std::uintptr_t, 7>{0, 1, 2, 3, 5, 6, 7}) {
            Request req = aligned({1, 8704, 6656});
            req.*field = addr;
            expect_rejected(req);
        }
    }
}
} // namespace

int main() {
    check_valid_catalog();
    check_shapes_and_descriptors();
    check_alignment();
}
