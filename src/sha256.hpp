#pragma once
#include <cstddef>
#include <cstdint>
#include <string>

namespace csy {

class Sha256 {
public:
    void update(const char* data, size_t size);
    std::string hex_digest() const;

private:
    uint32_t state_[8] = {0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a,
                          0x510e527f, 0x9b05688c, 0x1f83d9ab, 0x5be0cd19};
    unsigned char pending_[64] = {};
    uint64_t bytes_ = 0;
};

std::string sha256_hex(const std::string& message);
std::string sha256_hex(const char* data, size_t size);

}
