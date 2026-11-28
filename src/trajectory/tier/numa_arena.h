#pragma once

// Host memory for one CPU socket (NUMA node): the node pool's DRAM.
//
// On x86 multi-GPU servers host DRAM belongs to the sockets: a GPU reaches
// its own socket's DRAM over PCIe directly, the other socket's through the
// inter-socket link (slower). An arena is placed on one socket:
//   1. 2 MB HugePages if the system has them reserved (vm.nr_hugepages), else
//      normal pages with a transparent-huge-page hint;
//   2. bound to the socket's memory (mbind), so pages never land elsewhere;
//   3. every page first-touched by threads running on that socket's CPUs.
// Pinning for DMA (cudaHostRegister) is done once, by whoever owns the GPUs;
// HugePages make it fast and cut GPU address-translation entries 512x.

#include <cstdint>
#include <memory>
#include <string>

#include "common/status.h"

namespace sunlight::trajectory {

class NumaArena {
 public:
  // numa = -1: no placement (one-socket machines, containers without NUMA).
  static Status Create(int numa, uint64_t bytes, std::unique_ptr<NumaArena>* out);
  ~NumaArena();
  NumaArena(const NumaArena&) = delete;
  NumaArena& operator=(const NumaArena&) = delete;

  uint8_t* base() const { return base_; }
  uint64_t size() const { return size_; }
  int numa() const { return numa_; }
  bool huge_pages() const { return huge_; }  // false: fell back to normal pages
  bool bound() const { return bound_; }      // false: placement not enforced
  // What placement actually got (fallbacks named), for the startup log.
  std::string Describe() const;

  // NUMA nodes this machine exposes (1 when it has none / we can't tell).
  static int Nodes();
  // The socket a PCI device (e.g. a GPU, "0000:1a:00.0") hangs off; -1 if unknown.
  static int NodeOfPciDevice(const std::string& bus_id);
  // RLIMIT_MEMLOCK: bytes this process may pin (UINT64_MAX = unlimited).
  static uint64_t MemlockLimit();

 private:
  NumaArena() = default;

  uint8_t* base_ = nullptr;
  uint64_t size_ = 0;
  int numa_ = -1;
  bool huge_ = false;
  bool bound_ = false;
};

} 
