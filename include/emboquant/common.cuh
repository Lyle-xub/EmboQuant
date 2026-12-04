#pragma once
#include <cstddef>
#include <cstdint>

namespace emboquant {

// Optional null buffers satisfy alignment and are validated separately.
inline bool aligned(const void *p, std::size_t bytes) {
    return (reinterpret_cast<std::uintptr_t>(p) & (bytes - 1)) == 0;
}

}  // namespace emboquant
