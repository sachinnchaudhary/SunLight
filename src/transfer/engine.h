#pragma once 

#include <memory>
#include <shared_mutex>  
#include <string>  
#include <unordered_map>  
#include <vector>  

#include "common/status.h"
#include "metadata/metadata_store.h"
#include "transfer/batch.h"
#include "transfer/segment.h"
#include "transfer/segment_manager.h"
#include "transfer/transport/transport.h"
#include "transfer/types.h" 

namespace sunlight::transfer {  
    struct EngineConfig {  
        size_t slice_size = 64 * 1024;  
    };  

// Transfer Engine API.  
//   TransferEngine te("nodeA", &store);
//   te.InstallTransport(std::make_unique<LocalTransport>());  // tried first
//   te.InstallTransport(std::make_unique<TcpTransport>());    // fallback
//   te.RegisterLocalMemory(buf, len, "cpu:0");
//   te.OpenSegment("nodeB", &seg);
//   te.AllocateBatchID(n, &batch);
//   te.SubmitTransfer(batch, requests);
//   te.GetTransferStatus(batch, i, &st);   // poll until not kWaiting
//   te.FreeBatchID(batch);

class TransferEngine {  
    public: 
    TransferEngine(std::string name, metadata::MetadataStore* store, EngineConfig config = {});  
    TransferEngine(const TransferEngine&) = delete;  
    TransferEngine& operator=(const TransferEngine&) = delete;  
    
    const std::string& name() const {return local_.name(); } 
    Status InstallTransport(std::unique_ptr<Transport> transport);  

    Status RegisterLocalMemory(void* addr, size_t length, const std::string& location, bool remote_accessible = true);  
    Status UnregisterLocalMemory(void* addr);

    Status OpenSegment(const std::string& name, SegmentID* id);  
    Status CloseSegment(SegmentID id);  

    Status AllocateBatchID(size_t capacity, BatchID* id);
    Status SubmitTransfer(BatchID id, const std::vector<TransferRequest>& requests);  
    Status GetTransferStatus(BatchID id, size_t task_id, TransferStatus* status);
    Status GetBatchTransferStatus(BatchID id, TransferStatus* status);  

    Status FreeBatchID(BatchID id);

    private:  
    std::shared_ptr<BatchDesc> FindBatch(BatchID id) const;  
    Status BuildTask(const TransferRequest& req, size_t index, std::unique_ptr<TransferTask>* out, Transport** out_transport) const;  
    Transport* PickTransport(const SegmentDesc& target) const;

    EngineConfig config_;  
    metadata::MetadataStore* store_;
    LocalSegment local_;  
    SegmentManager segments_;  

    mutable std::shared_mutex batches_mu_;  
    BatchID next_batch_id_ = 0;
    std::unordered_map<BatchID, std::shared_ptr<BatchDesc>> batches_;  

    std::vector<std::unique_ptr<Transport>> transports_;
};  
}

