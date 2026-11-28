#pragma once

#include <cstdint>
#include <functional>
#include <memory>
#include <unordered_map>
#include <utility>
#include <vector>
#include <mutex>

#include "common/status.h"
#include "store/allocator/offset_allocator.h"
#include "trajectory/core/types.h"
#include "trajectory/tier/numa_arena.h"


namespace sunlight::trajectory {
    class HostTier {
        public:
        using Visitor = std::function<Status(uint32_t first, uint32_t pages, const uint8_t* src)>;

        // numa: the socket whose DRAM backs it (-1 = no placement). base() is
        // nullptr if the memory could not be allocated.
        HostTier(uint64_t capacity, uint64_t page_bytes, int numa = -1);
        ~HostTier();
        HostTier(const HostTier&) = delete;
        HostTier& operator = (const HostTier&) = delete;

        Status Reserve(const ChunkKey& c, uint8_t** dst);
        Status Visit(TrajId traj, uint32_t layer, uint32_t pages, const Visitor& fn) const;
        void Free(TrajId traj, uint32_t layer);

        uint8_t* base() const { return base_; }
        uint64_t capacity() const { return alloc_.capacity(); }
        uint64_t used() const { return alloc_.capacity() - alloc_.free_bytes(); }
        const NumaArena* arena() const { return arena_.get(); }
     private:
     struct Extent {
        uint32_t first = 0, pages = 0;
        store::Allocation a;
     };
     using LayerId = std::pair<TrajId, uint32_t>;
     struct LayerIdHash {
        size_t operator()(const LayerId& k) const {
      return std::hash<uint64_t>{}(k.first * 0x9E3779B97F4A7C15ull ^ k.second);
     }
    };
    uint64_t page_bytes_;
  std::unique_ptr<NumaArena> arena_;
  uint8_t* base_ = nullptr;
  store::OffsetAllocator alloc_;
  mutable std::mutex mu_;
  std::unordered_map<LayerId, std::vector<Extent>, LayerIdHash> layers_;
};
}