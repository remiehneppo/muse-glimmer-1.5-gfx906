#include "container.hpp"
#include <cassert>
#include <cstdio>
#include <cstring>
#include <fcntl.h>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <unistd.h>
#include <vector>

namespace {
using namespace muse;

void push_u16(std::vector<uint8_t> &b, uint16_t v) {
    b.push_back(uint8_t(v));
    b.push_back(uint8_t(v >> 8));
}
void push_u32(std::vector<uint8_t> &b, uint32_t v) {
    for (int i = 0; i < 4; ++i)
        b.push_back(uint8_t(v >> (8 * i)));
}
void push_u64(std::vector<uint8_t> &b, uint64_t v) {
    for (int i = 0; i < 8; ++i)
        b.push_back(uint8_t(v >> (8 * i)));
}

std::vector<uint8_t> make_test_container(uint32_t version = 1, uint32_t layout_id = 1,
                                         const std::string &rev = MUSE_REVISION) {
    // 1 tensor: "test.weight" BF16 [4] -> 8 bytes
    std::vector<uint8_t> payload = {1, 2, 3, 4, 5, 6, 7, 8};
    auto t_digest = sha256(payload.data(), payload.size());
    std::string name = "test.weight";

    std::vector<uint8_t> dir;
    push_u16(dir, uint16_t(name.size()));
    dir.push_back(DtypeBF16);
    dir.push_back(1); // rank
    push_u32(dir, 0);
    uint64_t data_offset = 4096;
    push_u64(dir, data_offset);
    push_u64(dir, payload.size());
    dir.insert(dir.end(), t_digest.begin(), t_digest.end());
    dir.insert(dir.end(), name.begin(), name.end());
    push_u64(dir, 4);

    auto dir_digest = sha256(dir.data(), dir.size());
    uint64_t file_size = data_offset + payload.size();

    std::vector<uint8_t> hdr;
    const char magic[8] = {'M', 'I', '5', '0', 'C', 'N', 'T', '\0'};
    hdr.insert(hdr.end(), magic, magic + 8);
    push_u32(hdr, version);
    push_u32(hdr, layout_id);
    push_u32(hdr, 4096);
    push_u32(hdr, 256);
    push_u32(hdr, 1); // tensor_count
    push_u32(hdr, 0);
    push_u64(hdr, 168);
    push_u64(hdr, dir.size());
    push_u64(hdr, data_offset);
    push_u64(hdr, file_size);
    assert(rev.size() == 40);
    hdr.insert(hdr.end(), rev.begin(), rev.end());
    hdr.insert(hdr.end(), dir_digest.begin(), dir_digest.end());
    auto hdr_digest = sha256(hdr.data(), hdr.size());
    hdr.insert(hdr.end(), hdr_digest.begin(), hdr_digest.end());
    assert(hdr.size() == 168);

    std::vector<uint8_t> file(file_size, 0);
    std::memcpy(file.data(), hdr.data(), hdr.size());
    std::memcpy(file.data() + 168, dir.data(), dir.size());
    std::memcpy(file.data() + data_offset, payload.data(), payload.size());
    return file;
}

struct TensorSpec {
    std::string name;
    uint8_t dtype;
    std::vector<uint64_t> shape;
    uint64_t offset;
    std::vector<uint8_t> payload;
};

std::vector<uint8_t> make_custom_container(const std::vector<TensorSpec> &specs, uint64_t file_size) {
    std::vector<uint8_t> dir;
    for (const auto &spec : specs) {
        auto t_digest = sha256(spec.payload.data(), spec.payload.size());
        push_u16(dir, uint16_t(spec.name.size()));
        dir.push_back(spec.dtype);
        dir.push_back(uint8_t(spec.shape.size()));
        push_u32(dir, 0);
        push_u64(dir, spec.offset);
        push_u64(dir, spec.payload.size());
        dir.insert(dir.end(), t_digest.begin(), t_digest.end());
        dir.insert(dir.end(), spec.name.begin(), spec.name.end());
        for (uint64_t dim : spec.shape) push_u64(dir, dim);
    }
    auto dir_digest = sha256(dir.data(), dir.size());
    uint64_t data_offset = 4096;

    std::vector<uint8_t> hdr;
    const char magic[8] = {'M', 'I', '5', '0', 'C', 'N', 'T', '\0'};
    hdr.insert(hdr.end(), magic, magic + 8);
    push_u32(hdr, 1);
    push_u32(hdr, 1);
    push_u32(hdr, 4096);
    push_u32(hdr, 256);
    push_u32(hdr, uint32_t(specs.size()));
    push_u32(hdr, 0);
    push_u64(hdr, 168);
    push_u64(hdr, dir.size());
    push_u64(hdr, data_offset);
    push_u64(hdr, file_size);
    const std::string &rev = MUSE_REVISION;
    assert(rev.size() == 40);
    hdr.insert(hdr.end(), rev.begin(), rev.end());
    hdr.insert(hdr.end(), dir_digest.begin(), dir_digest.end());
    auto hdr_digest = sha256(hdr.data(), hdr.size());
    hdr.insert(hdr.end(), hdr_digest.begin(), hdr_digest.end());
    assert(hdr.size() == 168);

    std::vector<uint8_t> file(file_size, 0);
    std::memcpy(file.data(), hdr.data(), hdr.size());
    std::memcpy(file.data() + 168, dir.data(), dir.size());
    for (const auto &spec : specs) {
        if (spec.offset + spec.payload.size() <= file_size) {
            std::memcpy(file.data() + spec.offset, spec.payload.data(), spec.payload.size());
        }
    }
    return file;
}

void write_bytes(const std::filesystem::path &p, const std::vector<uint8_t> &bytes) {
    std::ofstream f(p, std::ios::binary | std::ios::trunc);
    f.write(reinterpret_cast<const char *>(bytes.data()), static_cast<std::streamsize>(bytes.size()));
    assert(bool(f));
}

template <class Fn> void expect_throw(Fn &&fn) {
    bool threw = false;
    try {
        fn();
    } catch (const std::exception &) {
        threw = true;
    }
    assert(threw);
}
} // namespace

int main() {
    auto tmp = std::filesystem::temp_directory_path() / "muse_container_test.mi50";
    auto valid = make_test_container();
    write_bytes(tmp, valid);

    // Valid container opens, validates shape/dtype, and verifies tensor SHA-256.
    auto c = Container::open(tmp.string());
    assert(c.tensor_count() == 1);
    const auto &e = c.require("test.weight", DtypeBF16, {4});
    std::vector<uint8_t> out(8);
    c.read_tensor(e, out.data(), true);
    assert((out == std::vector<uint8_t>{1, 2, 3, 4, 5, 6, 7, 8}));

    // TOCTOU: replacing the file after open() must make read_tensor throw.
    // Keep an open fd to the original file so its inode cannot be recycled
    // for the replacement (unlink + rewrite would otherwise reuse it).
    {
        int keep_fd = ::open(tmp.c_str(), O_RDONLY);
        assert(keep_fd >= 0);
        std::filesystem::remove(tmp);
        write_bytes(tmp, valid);
        std::vector<uint8_t> replaced_out(8);
        bool toctou_threw = false;
        try {
            c.read_tensor(e, replaced_out.data(), true);
        } catch (const std::runtime_error &) {
            toctou_threw = true;
        }
        ::close(keep_fd);
        assert(toctou_threw);
    }

    // Wrong dtype/shape rejected
    expect_throw([&] { (void)c.require("test.weight", DtypeF16, {4}); });
    expect_throw([&] { (void)c.require("test.weight", DtypeBF16, {5}); });
    expect_throw([&] { (void)c.require("missing", DtypeBF16, {4}); });

    // Bad magic
    auto bad_magic = valid;
    bad_magic[0] = 'X';
    write_bytes(tmp, bad_magic);
    expect_throw([&] { (void)Container::open(tmp.string()); });

    // Bad version=2 (even with valid header SHA)
    write_bytes(tmp, make_test_container(2, 1));
    expect_throw([&] { (void)Container::open(tmp.string()); });

    // Bad revision
    write_bytes(tmp, make_test_container(1, 1, std::string(40, '0')));
    expect_throw([&] { (void)Container::open(tmp.string()); });

    // Corrupted header SHA-256
    auto bad_sha = valid;
    bad_sha[140] ^= 0xff;
    write_bytes(tmp, bad_sha);
    expect_throw([&] { (void)Container::open(tmp.string()); });

    // Truncated file
    auto trunc = valid;
    trunc.pop_back();
    write_bytes(tmp, trunc);
    expect_throw([&] { (void)Container::open(tmp.string()); });

    // Oversized tensor_count (DoS OOM guard before reserve())
    {
        auto dos = valid;
        dos[24] = 0xff;
        dos[25] = 0xff;
        dos[26] = 0xff;
        dos[27] = 0xff;
        auto h = sha256(dos.data(), kContainerHeaderSize - 32);
        std::memcpy(dos.data() + 136, h.data(), 32);
        write_bytes(tmp, dos);
        expect_throw([&] { (void)Container::open(tmp.string()); });
    }

    // Corrupted directory SHA-256 (with recomputed header SHA-256)
    {
        auto bad_dir_sha = valid;
        bad_dir_sha[104] ^= 0xff;
        auto h = sha256(bad_dir_sha.data(), 136);
        std::memcpy(bad_dir_sha.data() + 136, h.data(), 32);
        write_bytes(tmp, bad_dir_sha);
        expect_throw([&] { (void)Container::open(tmp.string()); });
    }

    // Corrupted tensor SHA-256: open succeeds, verified read throws.
    {
        auto bad_tensor = valid;
        bad_tensor[4096] ^= 0xff;
        write_bytes(tmp, bad_tensor);
        auto c2 = Container::open(tmp.string());
        const auto &e2 = c2.require("test.weight", DtypeBF16, {4});
        std::vector<uint8_t> out2(8);
        expect_throw([&] { c2.read_tensor(e2, out2.data(), true); });
    }

    // Overlapping tensor offsets
    write_bytes(tmp, make_custom_container({
        {"a", DtypeBF16, {4}, 4096, {1, 2, 3, 4, 5, 6, 7, 8}},
        {"b", DtypeBF16, {4}, 4096, {9, 10, 11, 12, 13, 14, 15, 16}},
    }, 4096 + 8));
    expect_throw([&] { (void)Container::open(tmp.string()); });

    // Misaligned tensor offset
    write_bytes(tmp, make_custom_container({
        {"misaligned", DtypeBF16, {4}, 4096 + 8, {1, 2, 3, 4, 5, 6, 7, 8}},
    }, 4096 + 16));
    expect_throw([&] { (void)Container::open(tmp.string()); });

    // Duplicate tensor names
    write_bytes(tmp, make_custom_container({
        {"dup.weight", DtypeBF16, {4}, 4096, {1, 2, 3, 4, 5, 6, 7, 8}},
        {"dup.weight", DtypeBF16, {4}, 4352, {9, 10, 11, 12, 13, 14, 15, 16}},
    }, 4352 + 8));
    expect_throw([&] { (void)Container::open(tmp.string()); });

    // NUL byte in tensor name
    write_bytes(tmp, make_custom_container({
        {std::string("bad\0name", 8), DtypeBF16, {4}, 4096, {1, 2, 3, 4, 5, 6, 7, 8}},
    }, 4096 + 8));
    expect_throw([&] { (void)Container::open(tmp.string()); });

    // Shape multiplication overflow
    write_bytes(tmp, make_custom_container({
        {"overflow", DtypeBF16, {1ULL << 40, 1ULL << 40}, 4096, {1, 2, 3, 4, 5, 6, 7, 8}},
    }, 4096 + 8));
    expect_throw([&] { (void)Container::open(tmp.string()); });

    std::filesystem::remove(tmp);
    std::cout << "container host tests PASS\n";
    return 0;
}
