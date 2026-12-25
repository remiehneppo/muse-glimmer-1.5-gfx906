#pragma once
#include "bench_input.hpp"
#include <iomanip>
#include <ostream>

namespace muse {
struct ReductionErrors {
    Error group, row, group_meta, row_meta, delta;
    ReductionErrors(const GemvInput &in, const std::vector<float> &by_group,
                    const std::vector<float> &by_row)
        : group(error(by_group, in.grouped)), row(error(by_row, in.grouped)),
          group_meta(error(by_group, in.meta)), row_meta(error(by_row, in.meta)),
          delta(error(by_row, by_group)) {
        if (group.rel_l2 >= 1e-5 || row.rel_l2 >= 1e-5)
            throw std::runtime_error("reduction mismatch with grouped reference");
    }

    void write(const GemvInput &in, std::ostream &out) const {
        out << std::setprecision(17) << "{\"revision\":" << json_string(MUSE_REVISION)
            << ",\"seed\":" << in.seed << ",\"n\":" << in.n << ",\"k\":" << in.k
            << ",\"local_dots_checked\":" << in.codes.size()
            << ",\"group_rel_l2\":" << group.rel_l2 << ",\"group_max_abs\":" << group.max_abs
            << ",\"row_rel_l2\":" << row.rel_l2 << ",\"row_max_abs\":" << row.max_abs
            << ",\"group_meta_rel_l2\":" << group_meta.rel_l2
            << ",\"group_meta_max_abs\":" << group_meta.max_abs
            << ",\"row_meta_rel_l2\":" << row_meta.rel_l2
            << ",\"row_meta_max_abs\":" << row_meta.max_abs
            << ",\"delta_rel_l2\":" << delta.rel_l2 << ",\"delta_max_abs\":" << delta.max_abs;
    }
};
} // namespace muse
