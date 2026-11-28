#pragma once  
#include <condition_variable> 
#include <cstddef> 
#include <deque>  
#include <mutex>  
#include <thread> 
#include <vector>  

#include "transfer/transport/transport.h" 

namespace sunlight::transfer {  
    struct LocalTransportConfig {  
        size_t num_workers = 1;  
    };  

    class LocalTransport final: public Transport { 
        public: 
        explicit LocalTransport(LocalTransportConfig config = {});  
        ~LocalTransport() override;  

        LocalTransport(const LocalTransport&) = delete;  
        LocalTransport& operator=(const LocalTransport&) = delete;  

        const char* name() const override {return "local"; }
        bool CanReach(const SegmentDesc& target) const override { 
            return IsSegmentInProcess(target.name);  
        }
        Status SubmitSlices(const std::vector<Slice*>& slices) override;  

        private: 
        void WorkerLoop();  
        static void Execute(Slice* slice);  

        std::mutex mu_;  
        std::condition_variable cv_;  
        std::deque<Slice*> queue_;  
        bool stopping_ = false;  

        std::vector<std::thread> workers_;  
    };  
}

