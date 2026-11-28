#pragma once 
#include <cstddef>
#include <cstdint>  
#include <mutex>  
#include <vector>

#include "common/status.h"  

namespace sunlight::store {  

    inline constexpr uint32_t kNoNode = UINT32_MAX;  

    struct Allocation {  
        uint64_t offset = 0; 
        uint64_t size =0;  
        uint32_t node = kNoNode;  
        uint32_t gen = 0;  
        bool valid() const {return node != kNoNode;}
    };  

    class OffsetAllocator {  
        public:  
        explicit OffsetAllocator(uint64_t capacity, uint64_t alignment = 64);  
        OffsetAllocator(const OffsetAllocator&) = delete; 
        OffsetAllocator& operator=(const OffsetAllocator&) = delete;  
        Status Allocate(uint64_t size, Allocation* out);  

        Status Free(const Allocation& a);  

        uint64_t capacity() const {return capacity_;}  
        uint64_t alignment() const {return alignment_;}  
        uint64_t free_bytes() const;  
        size_t num_allocations() const;  
        uint64_t LargestFreeRegion() const;  

        private:  
        static constexpr uint32_t kBins = 64 * 8;  

        struct Node {  
            uint64_t offset = 0;  
            uint64_t size = 0;  
            uint32_t bin_prev = kNoNode;  
            uint32_t bin_next = kNoNode;  
            uint32_t prev = kNoNode;  
            uint32_t next = kNoNode;
            uint32_t gen = 0;  
            bool used = false;  
            bool alive = false;  
        };  

        uint32_t NewNode(uint64_t offset, uint64_t size);  
        void ReleaseNode(uint32_t n);  
        void InsertFree(uint32_t n);  
        void RemoveFree(uint32_t n);  
        uint32_t FindBin(uint32_t min_bin) const;  

        mutable std::mutex mu_;  
        uint64_t capacity_ = 0;  
        uint64_t alignment_ = 1;  
        uint64_t free_bytes_ = 0;  
        size_t num_allocations_ = 0;  
        
        uint64_t top_mask_ = 0;      // bit e: some bin with exponent e is non-empty
        uint8_t leaf_mask_[64] = {};  // bit m of [e]: bin e*8+m is non-empty
        uint32_t bin_head_[kBins];
        
        std::vector<Node> nodes_; 
        std::vector<uint32_t> spare_;  
    };  

    uint32_t SizeToBinFloor(uint64_t size);  
    uint32_t SizeToBinCeil(uint64_t size);  
    uint64_t BinToSize(uint32_t);  
}