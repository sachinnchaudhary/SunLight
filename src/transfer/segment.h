#pragma once  

#include <string_view>
#include <cstddef> 
#include <utility>
#include <cstdint>  
#include <map>  
#include <shared_mutex>  
#include <string>
#include <vector>

#include "common/status.h"  

namespace sunlight::transfer {  
    
    struct BufferDesc {  
       uint64_t addr = 0;  
       size_t length = 0;  
       std::string location;  
       bool remote_accessible = true;  
       bool Contains(uint64_t a, size_t len) const;  
    };  

    struct SegmentDesc {  
        std::string name;  
        std::vector<BufferDesc> buffers;  
        const BufferDesc* FindBuffer(uint64_t addr, size_t len) const;  
    };  

    class LocalSegment {  
        public:  
        explicit LocalSegment(std::string name);  
        ~LocalSegment();  

        LocalSegment(const LocalSegment&) = delete;  
        LocalSegment& operator=(const LocalSegment&) = delete;  
        
        const std::string& name() const {return name_;}  

        Status RegisterBuffer(void* addr, size_t length, std::string location, bool remote_accessible = true);  

        Status UnregisterBuffer(void* addr);  

        bool Contains(const void* addr, size_t len) const;  

        SegmentDesc Describe() const;  
        size_t num_buffers() const;  

        private: 
        std::string name_;  
        mutable std::shared_mutex mu_;  
        std::map<uint64_t, BufferDesc> buffers_; 
    };

    std::string EncodeSegmentDesc(const SegmentDesc& desc);  
    Status DecodeSegmentDesc(std::string_view text, SegmentDesc* out);

    bool IsSegmentInProcess(const std::string& name);
}

