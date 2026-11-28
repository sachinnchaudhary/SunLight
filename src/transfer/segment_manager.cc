#include "transfer/segment_manager.h"
#include <mutex> 
#include <utility> 


namespace sunlight::transfer {  
    std::string SegmentKey(const std::string& name) {return "sunlight/ram/" + name;}
    Status SegmentManager::PublishLocal() {  
        const SegmentDesc desc = local_ -> Describe();  
        return store_ -> Put(SegmentKey(desc.name), EncodeSegmentDesc(desc));  
    }
    Status SegmentManager::UnpublishLocal() { 
        return store_ -> Remove(SegmentKey(local_->name()));  
    }

    Status SegmentManager::Fetch(const std::string& name, std::shared_ptr<const SegmentDesc>* out) {  
        std::string text;  
        Status s = store_ -> Get(SegmentKey(name), &text);  
        if (!s.ok()) return s;  

        SegmentDesc desc;  
        s = DecodeSegmentDesc(text, &desc);  
        if (!s.ok()) return s;  

        if (desc.name != name) {  
            return Status::Internal("descriptor under key '" + name + "' is named '" + desc.name + "'");  
        }
        *out = std::make_shared<const SegmentDesc>(std::move(desc));  
        return Status::OK();  
    }
    Status SegmentManager::OpenSegment(const std::string& name, SegmentID* id) {  
        if (name.empty()) return Status::InvalidArgument("empty segment name");  
        {  
            std::shared_lock lock(mu_);  
            auto it = by_name_.find(name);  
            if (it != by_name_.end()) {  
                *id = it->second;  
                return Status::OK();  
            }
        }

        std::shared_ptr<const SegmentDesc> desc; 
        Status s = Fetch(name, &desc);  
        if (!s.ok()) return s;  

        std::unique_lock lock(mu_);  
        auto [it, inserted] = by_name_.try_emplace(name, next_id_);  
        if (inserted) { 
            by_id_.emplace(next_id_, std::move(desc));  
            ++next_id_; 
        }
        *id = it->second;  
        return Status::OK();  
    }
    Status SegmentManager::CloseSegment(SegmentID id) {  
        std::unique_lock lock(mu_);  
        auto it = by_id_.find(id);  
        if (it == by_id_.end()) return Status::NotFound("segment id is not open");  
        by_name_.erase(it->second->name);
        by_id_.erase(it);  
        return Status::OK();  
    }
    std::shared_ptr<const SegmentDesc> SegmentManager::GetSegment(SegmentID id) const {  
        std::shared_lock lock(mu_);  
        auto it = by_id_.find(id);  
        return it == by_id_.end() ?  nullptr: it->second;  
    }
    Status SegmentManager::RefreshSegment(SegmentID id) {  
        std::string name; 
        { 
            std::shared_lock lock(mu_);  
            auto it = by_id_.find(id);  
            if (it == by_id_.end()) return Status::NotFound("segment id is not open");  
            name = it->second->name;  
        }
        std::shared_ptr<const SegmentDesc> fresh;  
        Status s = Fetch(name, &fresh);  
        if (!s.ok()) return s;  

        std::unique_lock lock(mu_);  
        auto it = by_id_.find(id);  
        if (it == by_id_.end()) return Status::NotFound("segment closed during refresh");  
        it->second = std::move(fresh);  
        return Status::OK();
    }
}