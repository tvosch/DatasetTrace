// g++ -std=c++17 -I../sdsl/include -L../sdsl/lib indexing.cpp -o cpp/cpp_indexing -lsdsl -ldivsufsort -ldivsufsort64
// GCILK=true g++ -std=c++11 -I../parallel_sdsl/include -L../parallel_sdsl/lib indexing.cpp -o cpp/cpp_indexing -lsdsl -ldivsufsort -ldivsufsort64 -DCILKP -fcilkplus -O2

#include <sdsl/suffix_arrays.hpp>
#include <string>
#include <iostream>
#include <algorithm>
#include <iomanip>
#include <chrono>

// FM-index SA / ISA sampling: one suffix-array sample per FM_SA_DENS rows
// (locate), one inverse sample per FM_ISA_DENS text positions (extract).
// Must match engine/src/cpp_engine.h, which refuses an index built with other
// values. 64/128 since 2026-12-04 (was 32/64): index about 24% smaller, warm
// locate/extract still about 1-3 ms (scripts/test_sampling.sh, CHANGELOG).
#ifndef FM_SA_DENS
#define FM_SA_DENS 64
#endif
#ifndef FM_ISA_DENS
#define FM_ISA_DENS 128
#endif

using namespace sdsl;
using namespace std;
using namespace std::chrono;


int construct(string index_dir) {
    string index_file = index_dir + "/data.fm9";
    string meta_index_file = index_dir + "/meta.fm9";
    csa_wt<wt_huff<rrr_vector<127> >, FM_SA_DENS, FM_ISA_DENS> fm_index;
    csa_wt<wt_huff<rrr_vector<127> >, FM_SA_DENS, FM_ISA_DENS> metadata_index;

    if (!load_from_file(fm_index, index_file)) {
        memory_monitor::start();
        sdsl::cache_config config(true, index_dir, "data");
        construct(fm_index, index_dir + "/data", config, 1);
        store_to_file(fm_index, index_file);
        memory_monitor::stop();

        std::ofstream fout(index_dir + "/memory_traces.html");
        memory_monitor::write_memory_log<HTML_FORMAT>(fout);
        fout.close();
    }

    if (!load_from_file(metadata_index, meta_index_file)) {
        memory_monitor::start();
        sdsl::cache_config config(true, index_dir, "meta");
        construct(metadata_index, index_dir + "/meta", config, 1);
        store_to_file(metadata_index, meta_index_file);
        memory_monitor::stop();
    }

    return 0;
}

int main(int argc, char** argv) {
    if (argc != 2) {
        cerr << "Usage: " << argv[0] << " [directory to write index] | --sampling" << endl;
        return 1;
    }
    if (string(argv[1]) == "--sampling") {  // for indexing.py's manifest.json
        cout << "{\"sa_dens\": " << FM_SA_DENS << ", \"isa_dens\": " << FM_ISA_DENS << "}" << endl;
        return 0;
    }

    string index_directory = argv[1];

    construct(index_directory);

    return 0;
}
