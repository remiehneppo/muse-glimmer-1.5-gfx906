#include "unpack_case.hpp"
#include <cassert>
#include <cstring>

using namespace muse;

template <unsigned Width> void simulate(UnpackCase &data) {
    std::memset(data.output.data(), 0xff, data.output.size() * sizeof(Codes8));
    unsigned words = data.input.size();
    unsigned threads = unpack_blocks(words, Width) * unpack_threads;
    for (unsigned i = 0; i < threads; ++i)
        unpack_tile<Width>(data.input.data(), data.output.data() + guard_words, words, i);
    data.verify();
}

int main() {
    for (unsigned k : {4096, 6656, 19968}) {
        UnpackCase data(2049 * k / 8);
        simulate<1>(data);
        simulate<2>(data);
        simulate<4>(data);
    }
    for (unsigned words : {32, 96, 128, 160, 224, 256, 288, 480, 512, 544}) {
        UnpackCase data(words);
        simulate<1>(data);
        simulate<2>(data);
        simulate<4>(data);
        for (unsigned i : {guard_words - 1, guard_words + words - 1, guard_words + words}) {
            data.output[i].hi ^= 1;
            bool rejected = false;
            try {
                data.verify();
            } catch (const std::runtime_error &) {
                rejected = true;
            }
            assert(rejected);
            data.output[i].hi ^= 1;
        }
        std::memset(data.output.data() + guard_words, 0, words * sizeof(Codes8));
        data.verify(true);
    }
}
