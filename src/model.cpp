#include "model.hpp"
#include <bit>
#include <cstring>
#include <openssl/evp.h>
#include <string>
#include <sys/stat.h>
#include <vector>

namespace muse {
static_assert(sizeof(off_t) >= 8 && std::endian::native == std::endian::little);
static constexpr Tensor table[] = {
#include "tensors.inc"
};
static_assert(std::size(table) == 731);

std::span<const Tensor> tensors() {
    return table;
}
const Tensor &tensor(std::string_view name) {
    for (const auto &t : table)
        if (t.name == name)
            return t;
    throw std::invalid_argument("unknown tensor: " + std::string(name));
}

void Model::read(uint64_t offset, void *dst, size_t bytes) {
    if (offset > file_bytes || bytes > file_bytes - offset)
        throw std::out_of_range("invalid GGUF range");
    if (fseeko(file.get(), off_t(offset), SEEK_SET) || fread(dst, 1, bytes, file.get()) != bytes)
        throw std::runtime_error("GGUF read failed");
}

Model::Model(const char *path) {
    file.reset(fopen(path, "rb"));
    struct stat st{};
    if (!file || fstat(fileno(file.get()), &st) || !S_ISREG(st.st_mode) || st.st_size != file_bytes)
        throw std::runtime_error("expected a regular 15686273120-byte Muse GGUF");
    std::vector<unsigned char> buffer(header_bytes);
    read(0, buffer.data(), buffer.size());
    const uint64_t counts[] = {731, 35};
    if (memcmp(buffer.data(), "GGUF\3\0\0\0", 8) || memcmp(buffer.data() + 8, counts, 16))
        throw std::runtime_error("bad GGUF magic, version or counts");
    auto verify = [&](uint64_t length, std::string_view expected) {
        std::unique_ptr<EVP_MD_CTX, decltype(&EVP_MD_CTX_free)> ctx(EVP_MD_CTX_new(), EVP_MD_CTX_free);
        if (!ctx || !EVP_DigestInit_ex(ctx.get(), EVP_sha256(), nullptr))
            throw std::runtime_error("SHA256 initialization failed");
        for (uint64_t pos = 0; pos < length;) {
            size_t len = std::min(length - pos, buffer.size());
            if (pos)
                read(pos, buffer.data(), len);
            if (!EVP_DigestUpdate(ctx.get(), buffer.data(), len))
                throw std::runtime_error("SHA256 update failed");
            pos += len;
        }
        unsigned char digest[32];
        if (!EVP_DigestFinal_ex(ctx.get(), digest, nullptr))
            throw std::runtime_error("SHA256 failure");
        std::string hex;
        for (auto b : digest) {
            hex += "0123456789abcdef"[b >> 4];
            hex += "0123456789abcdef"[b & 15];
        }
        if (hex != expected)
            throw std::runtime_error("GGUF SHA256 mismatch: " + hex);
    };
    verify(header_bytes, "e9d70ae23254f1115229549006d8c8a48af76df94a811e3e5d294cbb676ce963");
    verify(file_bytes, "638bff03d01a73b9a6efb869f8044e629f42664e947d1fc41956cdc192d584fa");
}

Plan::Plan(int c, int u, Cache format) : capacity(c), chunk(u), cache(format) {
    if (c < 1 || c > max_context || u < 1 || u > std::min(c, 512))
        throw std::invalid_argument("expected 1 <= chunk <= min(capacity,512), capacity <= 1048576");
    if (format != Cache::P1 && format != Cache::QG && format != Cache::Q)
        throw std::invalid_argument("invalid KV format");
    ring = std::min(c, window + u);
}

void Plan::validate(int pos, std::span<const int> ids, int reserve) const {
    if (pos < 0 || pos > capacity || reserve < 0 || reserve > capacity - pos || ids.empty() ||
        ids.size() > size_t(capacity - pos - reserve))
        throw std::invalid_argument("empty input or context overflow");
    for (int id : ids)
        if (id < 0 || id >= vocab)
            throw std::invalid_argument("invalid token ID");
}
} // namespace muse
