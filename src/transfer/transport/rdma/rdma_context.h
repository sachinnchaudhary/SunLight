#pragma once  

#include <infiniband/verbs.h>  
#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>  

#include "common/status.h"  

namespace sunlight::transfer {  
    struct QpInfo {  
        uint8_t gid[16] = {};  
        uint16_t lid = 0;  
        uint8_t pad[2] = {};  
        uint32_t qpn = 0;  
        uint32_t psn = 0;  
    };
    static_assert(sizeof(QpInfo) == 28, "QpInfo layout changed");

    class RdmaContext {  
        public:  
        struct Options {  
            int gid_index = -1;  
            int cq_entries = 16384;  
            int max_wr = 256;  
        };  

        static Status Open(const std::string& device, const Options& opt, std::unique_ptr<RdmaContext>* out);  
        ~RdmaContext();  
        RdmaContext(const RdmaContext&) = delete;  
        RdmaContext& operator = (const RdmaContext&) = delete;  

        const std::string& name() const {return name_;}
        ibv_cq* cq() const {return cq_; }  
        int max_wr() const {return max_wr_;}  

        Status RegisterMemory(void* addr, size_t len, bool remote, ibv_mr** out) const;  

        Status CreateQp(ibv_qp** out) const;  
        QpInfo Describe(const ibv_qp* qp, uint32_t psn) const;  
        Status Connect(ibv_qp* qp, const QpInfo& remote, uint32_t local_psn) const;  

        private:  
        RdmaContext() = default;  

        std::string name_;  
        ibv_context* ctx_ = nullptr;  
        ibv_pd* pd_ = nullptr; 
        ibv_cq* cq_ = nullptr;  
        uint8_t port_ = 1;  
        int gid_index_ = 0;  
        ibv_gid gid_{}; 
        uint16_t lid_ = 0;  
        ibv_mtu mtu_ = IBV_MTU_1024;  
        int max_wr_ = 256;  
        uint8_t max_rd_atomic_ =16;  
     }; 
}


