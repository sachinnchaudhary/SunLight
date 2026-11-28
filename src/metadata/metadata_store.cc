#include "metadata/metadata_store.h"  

namespace sunlight::metadata {  
    
    Status InMemoryMetadataStore::Put(const std::string& key, const std::string& value) {  
         std::lock_guard lock(mu_);  
         kv_[key] = value;  
         return Status::OK();  
    } 

    Status InMemoryMetadataStore::Get(const std::string& key, std::string* value) {  
        std::lock_guard lock(mu_);  
        auto it = kv_.find(key);  
        if (it == kv_.end()) return Status::NotFound("metadata key not found: " + key);  
        *value = it->second;  
        return Status::OK();     
    }

    Status InMemoryMetadataStore::Remove(const std::string& key) {  
        std::lock_guard lock(mu_);  
        if (kv_.erase(key) == 0) return Status::NotFound("metadata key not found: " + key);  
        return Status::OK();  
    }
}

