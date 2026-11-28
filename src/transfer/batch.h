#pragma once  

#include <atomic> 
#include <cstddef>  
#include <cstdint>  
#include <memory>
#include <mutex>  
#include <vector>  

#include "transfer/segment.h"  
#include "transfer/types.h" 

namespace sunlight::transfer {  
   struct TransferTask;  

   struct Slice {  
    OpCode opcode = OpCode::kWrite;
    void* source = nullptr;  
    uint64_t target_addr = 0;  
    size_t length = 0;  
    TransferTask* task = nullptr;  

    void MarkSuccess();
    void MarkFailed();  
   };  

    struct TransferTask {  
        TransferRequest request;  
        std::shared_ptr<const SegmentDesc>target;  
        std::vector<Slice> slices;  
        
        std::atomic<size_t> success_slices{0};  
        std::atomic<size_t> failed_slices{0};  
        std::atomic<size_t> transferred_bytes{0};  

        bool Done() const {  
            return success_slices.load(std::memory_order_acquire) + 
            failed_slices.load(std::memory_order_acquire) == slices.size();   
        }
        TransferStatus Snapshot() const;  
    };  

    inline void Slice::MarkSuccess() {  
        task->transferred_bytes.fetch_add(length, std::memory_order_relaxed);  
        task->success_slices.fetch_add(1, std::memory_order_release);  
    }
    inline void Slice::MarkFailed() {  
        task->failed_slices.fetch_add(1, std::memory_order_release);  
    }
    inline TransferStatus TransferTask::Snapshot() const {  
        const size_t ok = success_slices.load(std::memory_order_acquire); 
        const size_t bad = failed_slices.load(std::memory_order_acquire);  

        TransferStatus st;  
        st.transferred_bytes = transferred_bytes.load(std::memory_order_relaxed);  
        if (ok + bad < slices.size()) {  
            st.state = TransferState::kWaiting;  
        } else if (bad > 0) {
            st.state = TransferState::kFailed;
        } else { 
            st.state = TransferState::kCompleted;  
        }
        return st;  
    }
    struct BatchDesc {  
        BatchID id = kInvalidBatchID;  
        size_t capacity = 0;  
        std::mutex mu;  
        std::vector<std::unique_ptr<TransferTask>> tasks;  
    };  
}

