#pragma once

#include <sys/socket.h>
#include <sys/types.h>

#include <cerrno>
#include <cstddef>
#include <cstdint>

namespace sunlight::transfer {

inline constexpr uint32_t kWireMagic = 0x534C5431;  // "SLT1"

struct WireRequest {
  uint32_t magic = kWireMagic;
  uint8_t opcode = 0;     // OpCode
  uint8_t pad[3] = {};    // explicit padding, zeroed: no uninitialized bytes on the wire
  uint64_t addr = 0;      // receiver's virtual address
  uint64_t length = 0;
};
static_assert(sizeof(WireRequest) == 24, "wire header layout changed");

enum WireStatus : uint8_t {
  kWireOk = 0,
  kWireBadRequest = 1,  
  kWireOutOfRange = 2,  
};

inline bool SendAll(int fd, const void* buf, size_t len) {
  const auto* p = static_cast<const uint8_t*>(buf);
  while (len > 0) {
    ssize_t n = ::send(fd, p, len, MSG_NOSIGNAL);
    if (n < 0) {
      if (errno == EINTR) continue;  
      return false;
    }
    p += n;
    len -= static_cast<size_t>(n);
  }
  return true;
}

inline bool RecvAll(int fd, void* buf, size_t len) {
  auto* p = static_cast<uint8_t*>(buf);
  while (len > 0) {
    ssize_t n = ::recv(fd, p, len, 0);
    if (n == 0) return false; 
    if (n < 0) {
      if (errno == EINTR) continue;
      return false;  
    }
    p += n;
    len -= static_cast<size_t>(n);
  }
  return true;
}

}
