#pragma once 

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace sunlight::store {  

    using ObjectKey = std::string;  

    enum class ReplicaKind : uint8_t {
        kMemory,
        kDisk,
    };

    struct ReplicaDesc {
        std::string segment;   // memory: the segment; disk: the owning client (same name)
        uint64_t addr =0;      // memory only: absolute address in that segment
        uint64_t size = 0;     // the object's length
        ReplicaKind kind = ReplicaKind::kMemory;
        bool operator== (const ReplicaDesc&) const = default;
    };

    // Work the Master hands a disk-owning client on each disk heartbeat (S10).
    struct OffloadTask {
        std::string key;
        uint64_t addr = 0;  // the object's copy in THIS client's own segment
        uint64_t size = 0;
    };
    struct DiskTasks {
        std::vector<OffloadTask> offload;  // copy these from RAM to your SSD
        std::vector<std::string> drop;     // delete these from your SSD
    };

    enum class ObjectState: uint8_t {  
        kProcessing,  
        kComplete,  
    };

    struct ReplicateConfig {  
        size_t replica_num = 1;  
        bool soft_pin = false; 
        bool hard_pin = false;  
        std::string preferred_segment;  
    };  
}

