#pragma once
#include <algorithm>
#include <array>
#include <cerrno>
#include <cstdint>
#include <cstring>
#include <fcntl.h>
#include <fstream>
#include <initializer_list>
#include <limits>
#include <stdexcept>
#include <string>
#include <sys/stat.h>
#include <sys/types.h>
#include <unistd.h>
#include <unordered_map>
#include <utility>
#include <vector>

namespace muse {

// Self-contained SHA-256 implementation for container header, directory, and tensor verification.
class Sha256 {
    uint32_t state_[8]{0x6a09e667u, 0xbb67ae85u, 0x3c6ef372u, 0xa54ff53au,
                       0x510e527fu, 0x9b05688cu, 0x1f83d9abu, 0x5be0cd19u};
    uint64_t total_len_ = 0;
    uint8_t buf_[64]{};
    size_t buf_len_ = 0;

    static constexpr uint32_t kRound[64] = {
        0x428a2f98u, 0x71374491u, 0xb5c0fbcfu, 0xe9b5dba5u, 0x3956c25bu, 0x59f111f1u, 0x923f82a4u,
        0xab1c5ed5u, 0xd807aa98u, 0x12835b01u, 0x243185beu, 0x550c7dc3u, 0x72be5d74u, 0x80deb1feu,
        0x9bdc06a7u, 0xc19bf174u, 0xe49b69c1u, 0xefbe4786u, 0x0fc19dc6u, 0x240ca1ccu, 0x2de92c6fu,
        0x4a7484aau, 0x5cb0a9dcu, 0x76f988dau, 0x983e5152u, 0xa831c66du, 0xb00327c8u, 0xbf597fc7u,
        0xc6e00bf3u, 0xd5a79147u, 0x06ca6351u, 0x14292967u, 0x27b70a85u, 0x2e1b2138u, 0x4d2c6dfcu,
        0x53380d13u, 0x650a7354u, 0x766a0abbu, 0x81c2c92eu, 0x92722c85u, 0xa2bfe8a1u, 0xa81a664bu,
        0xc24b8b70u, 0xc76c51a3u, 0xd192e819u, 0xd6990624u, 0xf40e3585u, 0x106aa070u, 0x19a4c116u,
        0x1e376c08u, 0x2748774cu, 0x34b0bcb5u, 0x391c0cb3u, 0x4ed8aa4au, 0x5b9cca4fu, 0x682e6ff3u,
        0x748f82eeu, 0x78a5636fu, 0x84c87814u, 0x8cc70208u, 0x90befffau, 0xa4506cebu, 0xbef9a3f7u,
        0xc67178f2u};

    static inline uint32_t rotr(uint32_t x, uint32_t n) { return (x >> n) | (x << (32 - n)); }

    void compress(const uint8_t block[64]) {
        uint32_t w[64];
        for (int i = 0; i < 16; ++i) {
            w[i] = (uint32_t(block[i * 4]) << 24) | (uint32_t(block[i * 4 + 1]) << 16) |
                   (uint32_t(block[i * 4 + 2]) << 8) | uint32_t(block[i * 4 + 3]);
        }
        for (int i = 16; i < 64; ++i) {
            uint32_t s0 = rotr(w[i - 15], 7) ^ rotr(w[i - 15], 18) ^ (w[i - 15] >> 3);
            uint32_t s1 = rotr(w[i - 2], 17) ^ rotr(w[i - 2], 19) ^ (w[i - 2] >> 10);
            w[i] = w[i - 16] + s0 + w[i - 7] + s1;
        }
        uint32_t a = state_[0], b = state_[1], c = state_[2], d = state_[3];
        uint32_t e = state_[4], f = state_[5], g = state_[6], h = state_[7];
        for (int i = 0; i < 64; ++i) {
            uint32_t S1 = rotr(e, 6) ^ rotr(e, 11) ^ rotr(e, 25);
            uint32_t ch = (e & f) ^ ((~e) & g);
            uint32_t temp1 = h + S1 + ch + kRound[i] + w[i];
            uint32_t S0 = rotr(a, 2) ^ rotr(a, 13) ^ rotr(a, 22);
            uint32_t maj = (a & b) ^ (a & c) ^ (b & c);
            uint32_t temp2 = S0 + maj;
            h = g;
            g = f;
            f = e;
            e = d + temp1;
            d = c;
            c = b;
            b = a;
            a = temp1 + temp2;
        }
        state_[0] += a;
        state_[1] += b;
        state_[2] += c;
        state_[3] += d;
        state_[4] += e;
        state_[5] += f;
        state_[6] += g;
        state_[7] += h;
    }

public:
    void update(const void *src, size_t len) {
        const auto *p = static_cast<const uint8_t *>(src);
        total_len_ += len;
        if (buf_len_ > 0) {
            size_t take = std::min(size_t(64) - buf_len_, len);
            std::memcpy(buf_ + buf_len_, p, take);
            buf_len_ += take;
            p += take;
            len -= take;
            if (buf_len_ == 64) {
                compress(buf_);
                buf_len_ = 0;
            }
        }
        while (len >= 64) {
            compress(p);
            p += 64;
            len -= 64;
        }
        if (len > 0) {
            std::memcpy(buf_, p, len);
            buf_len_ = len;
        }
    }

    std::array<uint8_t, 32> finish() {
        uint64_t bit_len = total_len_ * 8;
        uint8_t pad = 0x80;
        update(&pad, 1);
        uint8_t zero = 0;
        while (buf_len_ != 56)
            update(&zero, 1);
        uint8_t len_be[8];
        for (int i = 0; i < 8; ++i)
            len_be[i] = uint8_t(bit_len >> (56 - i * 8));
        update(len_be, 8);
        std::array<uint8_t, 32> out{};
        for (int i = 0; i < 8; ++i) {
            out[i * 4] = uint8_t(state_[i] >> 24);
            out[i * 4 + 1] = uint8_t(state_[i] >> 16);
            out[i * 4 + 2] = uint8_t(state_[i] >> 8);
            out[i * 4 + 3] = uint8_t(state_[i]);
        }
        return out;
    }
};

inline std::array<uint8_t, 32> sha256(const void *data, size_t len) {
    Sha256 ctx;
    ctx.update(data, len);
    return ctx.finish();
}

constexpr uint32_t kContainerVersion = 1;
constexpr uint32_t kContainerLayoutId = 1;
constexpr uint32_t kContainerDataAlign = 4096;
constexpr uint32_t kContainerTensorAlign = 256;
constexpr size_t kContainerHeaderSize = 168;
constexpr size_t kContainerEntryFixedSize = 56;
constexpr size_t kContainerMaxDirBytes = 64ULL << 20;

enum DtypeCode : uint8_t {
    DtypeU8 = 1,
    DtypeF16 = 2,
    DtypeBF16 = 3,
};

inline size_t dtype_itemsize(uint8_t code) {
    switch (code) {
    case DtypeU8:
        return 1;
    case DtypeF16:
    case DtypeBF16:
        return 2;
    default:
        throw std::runtime_error("unknown dtype code: " + std::to_string(code));
    }
}

// Move-only RAII owner for a container file descriptor.
struct ContainerFd {
    int fd = -1;

    explicit ContainerFd(int fd_) : fd(fd_) {}
    ContainerFd(const ContainerFd &) = delete;
    ContainerFd &operator=(const ContainerFd &) = delete;
    ContainerFd(ContainerFd &&other) noexcept : fd(std::exchange(other.fd, -1)) {}
    ContainerFd &operator=(ContainerFd &&other) noexcept {
        if (this != &other) {
            if (fd >= 0)
                ::close(fd);
            fd = std::exchange(other.fd, -1);
        }
        return *this;
    }
    ~ContainerFd() {
        if (fd >= 0)
            ::close(fd);
    }
};

struct TensorEntry {
    std::string name;
    uint8_t dtype_code = 0;
    std::vector<uint64_t> shape;
    uint64_t offset = 0;
    uint64_t nbytes = 0;
    std::array<uint8_t, 32> sha256{};
};

class Container {
    std::string path_;
    std::string revision_;
    uint64_t data_offset_ = 0;
    uint64_t file_size_ = 0;
    dev_t dev_ = 0;
    ino_t ino_ = 0;
    uint64_t stat_size_ = 0;
    std::vector<TensorEntry> entries_;
    std::unordered_map<std::string, size_t> by_name_;

    static uint16_t read_u16(const uint8_t *p) {
        return uint16_t(p[0]) | (uint16_t(p[1]) << 8);
    }
    static uint32_t read_u32(const uint8_t *p) {
        return uint32_t(p[0]) | (uint32_t(p[1]) << 8) | (uint32_t(p[2]) << 16) |
               (uint32_t(p[3]) << 24);
    }
    static uint64_t read_u64(const uint8_t *p) {
        uint64_t v = 0;
        for (int i = 0; i < 8; ++i)
            v |= uint64_t(p[i]) << (8 * i);
        return v;
    }
    static uint64_t align_up_u64(uint64_t v, uint64_t align) {
        uint64_t rem = v % align;
        return rem == 0 ? v : v + (align - rem);
    }

    static void pread_exact(int fd, void *dst, size_t nbytes, uint64_t off,
                            const std::string &label) {
        size_t got = 0;
        while (got < nbytes) {
            ssize_t r = ::pread(fd, static_cast<uint8_t *>(dst) + got, nbytes - got,
                                static_cast<off_t>(off + got));
            if (r < 0) {
                if (errno == EINTR)
                    continue;
                throw std::runtime_error("pread failed for " + label + ": " +
                                         std::strerror(errno));
            }
            if (r == 0)
                throw std::runtime_error("unexpected EOF reading " + label);
            got += static_cast<size_t>(r);
        }
    }

public:
#ifdef MUSE_REVISION
    static Container open(const std::string &path,
                          const std::string &expected_revision = MUSE_REVISION) {
#else
    static Container open(const std::string &path, const std::string &expected_revision = "") {
#endif
        int raw_fd = ::open(path.c_str(), O_RDONLY);
        if (raw_fd < 0)
            throw std::runtime_error("cannot open container: " + path);
        ContainerFd fd(raw_fd);
        struct stat st{};
        if (::fstat(fd.fd, &st) != 0)
            throw std::runtime_error("fstat failed for container: " + path);
        if (!S_ISREG(st.st_mode))
            throw std::runtime_error("container is not a regular file: " + path);
        if (static_cast<int64_t>(st.st_size) < 0 ||
            uint64_t(st.st_size) < kContainerHeaderSize)
            throw std::runtime_error("container shorter than header");
        uint64_t actual_size = uint64_t(st.st_size);

        uint8_t hdr[kContainerHeaderSize];
        pread_exact(fd.fd, hdr, kContainerHeaderSize, 0, "container header");

        if (std::memcmp(hdr, "MI50CNT\0", 8) != 0)
            throw std::runtime_error("invalid container magic");
        uint32_t version = read_u32(hdr + 8);
        uint32_t layout_id = read_u32(hdr + 12);
        uint32_t data_align = read_u32(hdr + 16);
        uint32_t tensor_align = read_u32(hdr + 20);
        uint32_t tensor_count = read_u32(hdr + 24);
        uint32_t reserved = read_u32(hdr + 28);
        uint64_t dir_offset = read_u64(hdr + 32);
        uint64_t dir_length = read_u64(hdr + 40);
        uint64_t data_offset = read_u64(hdr + 48);
        uint64_t file_size = read_u64(hdr + 56);
        std::string revision(reinterpret_cast<const char *>(hdr + 64), 40);

        if (version != kContainerVersion)
            throw std::runtime_error("unsupported container version: " + std::to_string(version));
        if (layout_id != kContainerLayoutId)
            throw std::runtime_error("unsupported layout ID: " + std::to_string(layout_id));
        if (data_align != kContainerDataAlign || tensor_align != kContainerTensorAlign)
            throw std::runtime_error("unsupported container alignment");
        if (reserved != 0)
            throw std::runtime_error("non-zero reserved header field");
        if (!expected_revision.empty() && revision != expected_revision)
            throw std::runtime_error("unexpected model revision in container: " + revision);

        auto hdr_digest = sha256(hdr, kContainerHeaderSize - 32);
        if (std::memcmp(hdr_digest.data(), hdr + 136, 32) != 0)
            throw std::runtime_error("container header checksum mismatch");

        if (dir_offset != kContainerHeaderSize)
            throw std::runtime_error("invalid directory offset");
        if (dir_length > kContainerMaxDirBytes ||
            dir_length > actual_size - kContainerHeaderSize)
            throw std::runtime_error("invalid directory length");
        if (align_up_u64(dir_offset + dir_length, kContainerDataAlign) != data_offset)
            throw std::runtime_error("invalid data offset");
        if (file_size != actual_size || data_offset > file_size)
            throw std::runtime_error("container file size mismatch");

        std::vector<uint8_t> dir(dir_length);
        pread_exact(fd.fd, dir.data(), dir_length, kContainerHeaderSize, "container directory");
        auto dir_digest = sha256(dir.data(), dir.size());
        if (std::memcmp(dir_digest.data(), hdr + 104, 32) != 0)
            throw std::runtime_error("container directory checksum mismatch");

        Container c;
        c.path_ = path;
        c.revision_ = revision;
        c.data_offset_ = data_offset;
        c.file_size_ = file_size;
        c.dev_ = st.st_dev;
        c.ino_ = st.st_ino;
        c.stat_size_ = uint64_t(st.st_size);
        if (uint64_t(tensor_count) * kContainerEntryFixedSize > dir.size())
            throw std::runtime_error("container tensor count exceeds directory size");
        c.entries_.reserve(tensor_count);

        size_t cursor = 0;
        for (uint32_t i = 0; i < tensor_count; ++i) {
            if (cursor + kContainerEntryFixedSize > dir.size())
                throw std::runtime_error("truncated directory entry");
            uint16_t name_len = read_u16(dir.data() + cursor);
            uint8_t dtype_code = dir[cursor + 2];
            uint8_t rank = dir[cursor + 3];
            uint32_t entry_res = read_u32(dir.data() + cursor + 4);
            uint64_t offset = read_u64(dir.data() + cursor + 8);
            uint64_t nbytes = read_u64(dir.data() + cursor + 16);
            std::array<uint8_t, 32> digest{};
            std::memcpy(digest.data(), dir.data() + cursor + 24, 32);
            cursor += kContainerEntryFixedSize;

            if (entry_res != 0 || name_len == 0 || rank == 0)
                throw std::runtime_error("invalid directory entry metadata");
            size_t itemsize = dtype_itemsize(dtype_code);
            size_t shape_bytes = size_t(rank) * 8;
            if (cursor + name_len + shape_bytes > dir.size())
                throw std::runtime_error("truncated directory entry payload");

            std::string name(reinterpret_cast<const char *>(dir.data() + cursor), name_len);
            cursor += name_len;
            if (name.find('\0') != std::string::npos)
                throw std::runtime_error("NUL byte in tensor name");
            if (c.by_name_.count(name))
                throw std::runtime_error("duplicate tensor name: " + name);

            std::vector<uint64_t> shape(rank);
            uint64_t expected_nbytes = itemsize;
            for (uint8_t r = 0; r < rank; ++r) {
                uint64_t dim = read_u64(dir.data() + cursor + size_t(r) * 8);
                if (dim == 0 || expected_nbytes > std::numeric_limits<uint64_t>::max() / dim)
                    throw std::runtime_error("invalid tensor shape for " + name);
                expected_nbytes *= dim;
                shape[r] = dim;
            }
            cursor += shape_bytes;

            if (nbytes != expected_nbytes)
                throw std::runtime_error("tensor byte length mismatch for " + name);
            if (offset < data_offset || (offset % kContainerTensorAlign) != 0 ||
                offset > file_size || nbytes > file_size - offset)
                throw std::runtime_error("invalid tensor range for " + name);

            c.by_name_.emplace(name, c.entries_.size());
            c.entries_.push_back(
                TensorEntry{std::move(name), dtype_code, std::move(shape), offset, nbytes, digest});
        }
        if (cursor != dir.size())
            throw std::runtime_error("trailing bytes in container directory");

        // Verify non-overlapping, ascending layout matching container.py.
        std::vector<size_t> order(c.entries_.size());
        for (size_t i = 0; i < order.size(); ++i)
            order[i] = i;
        std::sort(order.begin(), order.end(), [&](size_t a, size_t b) {
            return c.entries_[a].offset < c.entries_[b].offset;
        });
        uint64_t prev_end = data_offset;
        for (size_t idx : order) {
            const auto &e = c.entries_[idx];
            if (e.offset < prev_end ||
                e.offset != align_up_u64(prev_end, kContainerTensorAlign))
                throw std::runtime_error("overlapping or invalid gap before " + e.name);
            prev_end = e.offset + e.nbytes;
        }
        if (prev_end != file_size)
            throw std::runtime_error("container trailing bytes after final tensor");

        return c;
    }

    const std::string &path() const { return path_; }
    const std::string &revision() const { return revision_; }
    size_t tensor_count() const { return entries_.size(); }
    const std::vector<TensorEntry> &entries() const { return entries_; }

    const TensorEntry &require(const std::string &name, uint8_t expected_dtype,
                               std::initializer_list<uint64_t> expected_shape) const {
        auto it = by_name_.find(name);
        if (it == by_name_.end())
            throw std::runtime_error("missing tensor in container: " + name);
        const TensorEntry &e = entries_[it->second];
        if (e.dtype_code != expected_dtype)
            throw std::runtime_error("dtype mismatch for tensor: " + name);
        if (e.shape.size() != expected_shape.size() ||
            !std::equal(e.shape.begin(), e.shape.end(), expected_shape.begin()))
            throw std::runtime_error("shape mismatch for tensor: " + name);
        return e;
    }

    void verify_fd_identity(int fd) const {
        struct stat st{};
        if (::fstat(fd, &st) != 0)
            throw std::runtime_error("fstat failed for container: " + path_);
        if (!S_ISREG(st.st_mode))
            throw std::runtime_error("container is not a regular file: " + path_);
        if (st.st_dev != dev_ || st.st_ino != ino_ || uint64_t(st.st_size) != stat_size_)
            throw std::runtime_error("container file changed on disk (TOCTOU): " + path_);
    }

    ContainerFd open_verified_fd(int extra_flags = 0) const {
        int fd = ::open(path_.c_str(), O_RDONLY | extra_flags);
        if (fd < 0)
            throw std::runtime_error("cannot reopen container: " + path_);
        ContainerFd wrapped(fd);
        verify_fd_identity(fd);
        return wrapped;
    }

    void read_tensor_fd(int fd, const TensorEntry &e, void *dst, bool verify_sha256 = true) const {
        pread_exact(fd, dst, static_cast<size_t>(e.nbytes), e.offset, "tensor " + e.name);
        if (verify_sha256) {
            auto got = sha256(dst, static_cast<size_t>(e.nbytes));
            if (got != e.sha256)
                throw std::runtime_error("tensor SHA-256 mismatch: " + e.name);
        }
    }

    std::ifstream open_tensor(const TensorEntry &e) const {
        struct stat st{};
        if (::stat(path_.c_str(), &st) != 0)
            throw std::runtime_error("cannot stat container: " + path_);
        if (!S_ISREG(st.st_mode) || st.st_dev != dev_ || st.st_ino != ino_ ||
            uint64_t(st.st_size) != stat_size_)
            throw std::runtime_error("container file changed on disk (TOCTOU): " + path_);
        std::ifstream f(path_, std::ios::binary);
        if (!f)
            throw std::runtime_error("cannot reopen container: " + path_);
        f.seekg(static_cast<std::streamoff>(e.offset));
        return f;
    }

    void read_tensor(const TensorEntry &e, void *dst, bool verify_sha256 = true) const {
        auto fd = open_verified_fd();
        read_tensor_fd(fd.fd, e, dst, verify_sha256);
    }
};

} // namespace muse
