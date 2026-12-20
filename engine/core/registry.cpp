// The family registry: a sorted name -> maker table behind one mutex. Lookups happen once per load or per step (a
// map find), never inside a recorded graph.
#include "registry.h"

#include <map>
#include <mutex>

namespace tlm {

namespace {
struct Table {
    std::mutex m;
    std::map<std::string, FamilyMaker> makers;
};
Table& table() {                       // made on first use, so registrations from static objects in any order work
    static Table t;
    return t;
}
} // namespace

bool add_family(const char* arch, FamilyMaker make) {
    if (!arch || !*arch || !make) return false;
    Table& t = table();
    std::lock_guard<std::mutex> g(t.m);
    return t.makers.emplace(arch, make).second;
}

void register_family(const char* arch, FamilyMaker make) { (void)add_family(arch, make); }

bool has_family(const std::string& arch) {
    Table& t = table();
    std::lock_guard<std::mutex> g(t.m);
    return t.makers.count(arch) != 0;
}

std::unique_ptr<Family> make_family(const std::string& arch) {
    FamilyMaker make = nullptr;
    {
        Table& t = table();
        std::lock_guard<std::mutex> g(t.m);
        auto it = t.makers.find(arch);
        if (it == t.makers.end()) return nullptr;
        make = it->second;
    }
    return make();                     // outside the lock: a maker may itself look things up
}

std::vector<std::string> family_names() {
    Table& t = table();
    std::lock_guard<std::mutex> g(t.m);
    std::vector<std::string> out;
    for (const auto& kv : t.makers) out.push_back(kv.first);
    return out;
}

} // namespace tlm
