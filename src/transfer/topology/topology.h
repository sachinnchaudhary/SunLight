#pragma once  
#include <cstddef>
#include <map>
#include <string>
#include <string_view>
#include <vector>

#include "common/status.h"


namespace sunlight::metadata {  
    class MetadataStore;  
}

namespace sunlight::transfer {  
struct TopologyEntry {  
std::vector<std::string> preferred;  
std::vector<std::string> fallback;  
bool operator ==(const TopologyEntry&) const = default;  
};  

class Topology { 
    public:  
    static Status Discover(const std::string& sysfs_root, Topology* out);  
    static Status Parse(std::string_view, Topology* out);  
    std::string ToJson() const;  

    Status SelectNic(std::string_view location, size_t retry, size_t hint, std::string* nic) const;  
    void Set(const std::string& location, TopologyEntry entry);  

    const std::map<std::string, TopologyEntry>& entries() const {return entries_;} 
    const std::vector<std::string>& nics() const {return nics_;}  
    bool empty() const {return nics_.empty();}

    private:
    void RebuildNics();  
    std::map<std::string, TopologyEntry> entries_;  
    std::vector<std::string>nics_;  
};  

std::string TopologyKey(const std::string& segment);  
Status PublishTopology(metadata::MetadataStore* store, const std::string& segment, const Topology& topo);  
Status FetchTopology(metadata::MetadataStore* store, const std::string& segment, Topology* out);

}