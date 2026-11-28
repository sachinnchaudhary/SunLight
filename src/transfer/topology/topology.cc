#include "transfer/topology/topology.h"

#include <algorithm>
#include <cctype>
#include <filesystem>
#include <fstream>
#include <set>

#include <nlohmann/json.hpp>

#include "metadata/metadata_store.h" 

namespace sunlight::transfer {  
    namespace fs = std::filesystem;  
    namespace {  
        struct PciDev {  
            std::string name;  
            std::vector<std::string> path;  

            int numa = -1;  
        };  
        std::string ReadLine(const fs::path& p) {  
            std::ifstream in(p);  
            std::string s;  
            std::getline(in, s);  
            return s;  
        }
        int ReadNuma(const fs::path& dev_dir) {  
            try {  
                return std::stoi(ReadLine(dev_dir / "numa_node"));
            } catch (...) { 
                return -1;  
            }
        }
        std::vector<std::string>PciPath(const fs::path& dev_link) {  
            std::error_code ec;   
            const fs::path real = fs::canonical(dev_link, ec);  
            if (ec) return {};  
            std::vector<std::string> out;  
            bool after_devices = false;  
            for(const auto& part : real) {  
                if (after_devices) out.push_back(part.string());  
                if(part == "devices") { 
                    after_devices = true;  
                    out.clear();     
                }
            }
            return out;  
        }
        size_t SharedDepth(const std::vector<std::string>& a, const std::vector<std::string>& b) {  
            if (a.empty() || b.empty()) return 0;  
            const size_t limit = std::min(a.size(), b.size()) -1; 
            size_t n = 0;  
            while(n < limit && a[n] == b[n]) ++n;  
            return n;  
        }
        template <typename Pred> 
        TopologyEntry Split(const std::vector<PciDev>& nics, Pred close) {  
            TopologyEntry e;  
            for (const PciDev& n : nics) (close(n) ? e.preferred : e.fallback).push_back(n.name);  
            return e;  
        }
    }

    Status Topology::Discover(const std::string& sysfs_root, Topology* out) { 
        const fs::path root(sysfs_root);  
        std::error_code ec;  
        Topology topo;  

        std::vector<PciDev> nics;  
        for (const auto& e: fs::directory_iterator(root / "class/infiniband", ec)) { 
            PciDev d;  
            d.name = e.path().filename().string();  
            d.path = PciPath(e.path() / "device");  
            d.numa = ReadNuma(e.path() / "device");  
            nics.push_back(std::move(d)); 
        }
        if (nics.empty()) { 
            *out = std::move(topo);  
            return Status::OK();  
        }
        std::sort(nics.begin(), nics.end(), 
    [](const PciDev& a, const PciDev& b) {return a.name < b.name;});  

    std::set<int> nodes;  
    for (const auto& e : fs::directory_iterator(root / "devices/system/node", ec)) { 
        const std::string n = e.path().filename().string();  
        if (n.rfind("node", 0) == 0 && n.size() > 4 && 
    std::all_of(n.begin() + 4, n.end(), [](unsigned char c) {return std::isdigit(c) != 0; })) { 
        nodes.insert(std::stoi(n.substr(4)));  
    }
   }
   if (nodes.empty()) nodes.insert(0);  
   for (int node: nodes) {  
    topo.entries_["cpu:" + std::to_string(node)] = 
    Split(nics, [&](const PciDev& n) {return n.numa == node;});  
   }
   std::vector<PciDev> gpus;  
   for (const auto& e: fs::directory_iterator(root / "bus/pci/devices", ec)) { 
    const std::string cls = ReadLine(e.path() / "class");
    if (ReadLine(e.path() / "vendor") != "0x10de") continue;
    if (cls.rfind("0x0300", 0) != 0 && cls.rfind("0x0302", 0) != 0) continue;  // VGA / 3D
    PciDev d;
    d.name = e.path().filename().string();
    d.path = PciPath(e.path());
    d.numa = ReadNuma(e.path());
    gpus.push_back(std::move(d));
   }
   std::sort(gpus.begin(), gpus.end(), 
[](const PciDev& a, const PciDev& b) {return a.name < b.name; });
for (size_t i = 0; i < gpus.size(); ++i) {
    const PciDev& g = gpus[i];
    size_t best = 0;
    for (const PciDev& n : nics) best = std::max(best, SharedDepth(g.path, n.path));
    TopologyEntry e =
        best >= 2
            // A NIC behind the same switch: DMA never crosses the CPU.
            ? Split(nics, [&](const PciDev& n) { return SharedDepth(g.path, n.path) == best; })
            // Otherwise the next best thing: same NUMA node.
            : Split(nics, [&](const PciDev& n) { return g.numa >= 0 && n.numa == g.numa; });
    topo.entries_["cuda:" + std::to_string(i)] = std::move(e);
  }
  
  topo.RebuildNics();  
  *out = std::move(topo);  
  return Status::OK();  
   }
   Status Topology::Parse(std::string_view json, Topology* out) {
  const nlohmann::json j = nlohmann::json::parse(json, nullptr, /*allow_exceptions=*/false);
  if (!j.is_object()) return Status::InvalidArgument("topology: not a JSON object");

  Topology topo;
  for (const auto& [location, value] : j.items()) {
    if (!value.is_array() || value.size() != 2 || !value[0].is_array() ||
        !value[1].is_array()) {
      return Status::InvalidArgument("topology: '" + location +
                                     "' must be [[preferred...], [fallback...]]");
    }
    TopologyEntry e;
    for (int k = 0; k < 2; ++k) {
      for (const auto& nic : value[k]) {
        if (!nic.is_string()) return Status::InvalidArgument("topology: NIC name not a string");
        (k == 0 ? e.preferred : e.fallback).push_back(nic.get<std::string>());
      }
    }
    topo.entries_[location] = std::move(e);
  }
  topo.RebuildNics();
  *out = std::move(topo);
  return Status::OK();
}
std::string Topology::ToJson() const {
  nlohmann::json j = nlohmann::json::object();
  for (const auto& [location, e] : entries_) j[location] = {e.preferred, e.fallback};
  return j.dump();
}
void Topology::Set(const std::string& location, TopologyEntry entry) {
  entries_[location] = std::move(entry);
  RebuildNics();
}

void Topology::RebuildNics() {
  std::set<std::string> all;
  for (const auto& [_, e] : entries_) {
    all.insert(e.preferred.begin(), e.preferred.end());
    all.insert(e.fallback.begin(), e.fallback.end());
  }
  nics_.assign(all.begin(), all.end());
}

Status Topology::SelectNic(std::string_view location, size_t retry, size_t hint,
                           std::string* nic) const {
  std::vector<std::string> candidates;
  auto it = entries_.find(std::string(location));
  if (it != entries_.end()) {
    const TopologyEntry& e = it->second;
    if (retry == 0 && !e.preferred.empty()) {
      *nic = e.preferred[hint % e.preferred.size()];
      return Status::OK();
    }
    candidates = e.preferred;
    candidates.insert(candidates.end(), e.fallback.begin(), e.fallback.end());
  }
  if (candidates.empty()) candidates = nics_;  // unknown location: anything goes
  if (candidates.empty()) return Status::NotFound("topology: no NIC for " + std::string(location));
  *nic = candidates[(hint + retry) % candidates.size()];
  return Status::OK();
}

std::string TopologyKey(const std::string& segment) { return "sunlight/topology/" + segment; }

Status PublishTopology(metadata::MetadataStore* store, const std::string& segment,
                       const Topology& topo) {
  return store->Put(TopologyKey(segment), topo.ToJson());
}

Status FetchTopology(metadata::MetadataStore* store, const std::string& segment,
                     Topology* out) {
  std::string text;
  Status s = store->Get(TopologyKey(segment), &text);
  if (!s.ok()) return s;
  return Topology::Parse(text, out);
}    
}

