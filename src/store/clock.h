#pragma once

#include <chrono>
#include <cstdint>

namespace sunlight::store {

// Every time rule in the Store (leases, pins, zombie timeouts) reads this:
// monotonic, never jumps when the wall clock is adjusted.
inline uint64_t NowMs() {
  return static_cast<uint64_t>(std::chrono::duration_cast<std::chrono::milliseconds>(
                                   std::chrono::steady_clock::now().time_since_epoch())
                                   .count());
}

}  // namespace sunlight::store
