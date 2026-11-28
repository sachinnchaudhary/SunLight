#include "transfer/segment.h"
#include <set>  
#include <algorithm>
#include <limits>
#include <mutex>
#include <nlohmann/json.hpp>  


namespace sunlight::transfer {

namespace {  
bool Overflows(uint64_t addr, size_t len) {
  return len > std::numeric_limits<uint64_t>::max() - addr;
}

std::mutex& RegistryMu() {  
    static std::mutex mu;  
    return mu; 
}
std::multiset<std::string>& Registry() {  
    static std::multiset<std::string> names;  
    return names;  
}
}  

bool BufferDesc::Contains(uint64_t a, size_t len) const {
  if (len == 0 || Overflows(a, len)) return false;
  return a >= addr && (a + len) <= (addr + length);
}

const BufferDesc* SegmentDesc::FindBuffer(uint64_t a, size_t len) const {
  auto it = std::upper_bound(
      buffers.begin(), buffers.end(), a,
      [](uint64_t value, const BufferDesc& b) { return value < b.addr; });
  if (it == buffers.begin()) return nullptr;  
  --it;
  return it->Contains(a, len) ? &*it : nullptr;
}

LocalSegment::LocalSegment(std::string name) : name_(std::move(name)) { 
    std::lock_guard lock(RegistryMu());  
    Registry().insert(name_);  
}
LocalSegment::~LocalSegment() {  
    std::lock_guard lock(RegistryMu());  
    auto& names = Registry();  
    names.erase(names.find(name_));  
}

bool IsSegmentInProcess(const std::string& name) {  
    std::lock_guard lock(RegistryMu());  
    return Registry().count(name) > 0;  
}
//LocalSegment
Status LocalSegment::RegisterBuffer(void* addr, size_t length,
                                    std::string location,
                                    bool remote_accessible) {
  const auto start = reinterpret_cast<uint64_t>(addr);
  if (Overflows(start, length)) {
    return Status::InvalidArgument("buffer range overflows address space");
  }
  const uint64_t end = start + length;

  std::unique_lock lock(mu_);  
  auto next = buffers_.lower_bound(start);
  if (next != buffers_.end() && next->first < end) {
    return Status::AlreadyExists("overlaps buffer starting at next address");
  }
  if (next != buffers_.begin()) {
    auto prev = std::prev(next);
    if (prev->first + prev->second.length > start) {
      return Status::AlreadyExists("overlaps previous buffer");
    }
  }

  buffers_.emplace(start, BufferDesc{start, length, std::move(location),
                                     remote_accessible});
  return Status::OK();
}

Status LocalSegment::UnregisterBuffer(void* addr) {
  std::unique_lock lock(mu_);
  auto it = buffers_.find(reinterpret_cast<uint64_t>(addr));
  if (it == buffers_.end()) {
    return Status::NotFound("no buffer registered at this address");
  }
  buffers_.erase(it);
  return Status::OK();
}

bool LocalSegment::Contains(const void* addr, size_t len) const {
  const auto a = reinterpret_cast<uint64_t>(addr);
  std::shared_lock lock(mu_); 

  auto it = buffers_.upper_bound(a); 
  if (it == buffers_.begin()) return false;
  --it;                              
  return it->second.Contains(a, len);
}

SegmentDesc LocalSegment::Describe() const {
  std::shared_lock lock(mu_);
  SegmentDesc desc;
  desc.name = name_;
  desc.buffers.reserve(buffers_.size());
  for (const auto& [start, buf] : buffers_) {  
    if (buf.remote_accessible) desc.buffers.push_back(buf);
  }
  return desc;  
}

size_t LocalSegment::num_buffers() const {
  std::shared_lock lock(mu_);
  return buffers_.size();
}


std::string EncodeSegmentDesc(const SegmentDesc& desc) {
  nlohmann::json j;
  j["name"] = desc.name;
  j["buffers"] = nlohmann::json::array();
  for (const auto& b : desc.buffers) {
    j["buffers"].push_back({
        {"addr", b.addr},
        {"length", b.length},
        {"location", b.location},
    });
  }
  return j.dump();
}

Status DecodeSegmentDesc(std::string_view text, SegmentDesc* out) {
  nlohmann::json j = nlohmann::json::parse(text, /*cb=*/nullptr,
                                           /*allow_exceptions=*/false);
  SegmentDesc d;
  try {
    d.name = j.at("name").get<std::string>();
    for (const auto& jb : j.at("buffers")) {
      BufferDesc b;
      b.addr = jb.at("addr").get<uint64_t>();
      b.length = jb.at("length").get<size_t>();
      b.location = jb.at("location").get<std::string>();
      b.remote_accessible = true;
      if (b.length == 0 || Overflows(b.addr, b.length)) {
        return Status::InvalidArgument("segment descriptor has an invalid buffer range");
      }
      d.buffers.push_back(std::move(b));
    }
  } catch (const nlohmann::json::exception& e) {
   
    return Status::InvalidArgument(std::string("malformed segment descriptor: ") + e.what());
  }

  if (d.name.empty()) return Status::InvalidArgument("segment descriptor has empty name");

  std::sort(d.buffers.begin(), d.buffers.end(),
            [](const BufferDesc& a, const BufferDesc& b) { return a.addr < b.addr; });
  for (size_t i = 1; i < d.buffers.size(); ++i) {
    const auto& prev = d.buffers[i - 1];
    if (prev.addr + prev.length > d.buffers[i].addr) {
      return Status::InvalidArgument("segment descriptor has overlapping buffers");
    }
  }

  *out = std::move(d);
  return Status::OK();
}

}  
