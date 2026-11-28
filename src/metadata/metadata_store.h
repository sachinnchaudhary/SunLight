#pragma once 

#include <map>  
#include <mutex>  
#include <string>  

#include "common/status.h" 

namespace sunlight::metadata {  
    class MetadataStore {  
      public: 
       virtual ~MetadataStore() = default;  

       virtual Status Put(const std::string& key, const std::string& value) = 0;  
       virtual Status Get(const std::string& key, std::string* value) = 0;  
       virtual Status Remove(const std::string& key) = 0;  
    };  

    class InMemoryMetadataStore final: public MetadataStore {  
        public:  
        Status Put(const std::string& key, const std::string& value) override; 
        Status Get(const std::string& key, std::string* valuue) override;
        Status Remove(const std::string& key) override;
        
        private:  
        std::mutex mu_;  
        std::map<std::string, std::string> kv_;  
    };  
}

