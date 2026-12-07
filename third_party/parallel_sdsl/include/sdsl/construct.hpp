/* sdsl - succinct data structures library
    Copyright (C) 2012 Simon Gog

    This program is free software: you can redistribute it and/or modify
    it under the terms of the GNU General Public License as published by
    the Free Software Foundation, either version 3 of the License, or
    (at your option) any later version.

    This program is distributed in the hope that it will be useful,
    but WITHOUT ANY WARRANTY; without even the implied warranty of
    MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
    GNU General Public License for more details.

    You should have received a copy of the GNU General Public License
    along with this program.  If not, see http://www.gnu.org/licenses/ .
*/
/*! \file construct.hpp
    \brief construct.hpp contains methods to construct indexes (compressed suffix arrays and trees).
	\author Simon Gog
*/

#ifndef INCLUDED_SDSL_CONSTRUCT
#define INCLUDED_SDSL_CONSTRUCT

#include "sdsl_concepts.hpp"
#include "int_vector.hpp"
#include "construct_lcp.hpp"
#include "construct_bwt.hpp"
#include "construct_sa.hpp"
#include "csa_sampling_strategy.hpp"
#include <string>
#include <algorithm>
#include <chrono>
#include <cstring>
#include <stdexcept>
#include <vector>
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

namespace sdsl
{

// forward declarations
template<class t_csa, uint8_t t_width>
class _sa_order_sampling;
template<class t_csa, uint8_t t_width>
class _isa_sampling;

template<class int_vector>
bool contains_no_zero_symbol(const int_vector& text, const std::string& file)
{
    for (int_vector_size_type i=0; i < text.size(); ++i) {
        if ((uint64_t)0 == text[i]) {
            throw std::logic_error(std::string("Error: File \"")+file+"\" contains zero symbol.");
            return false;
        }
    }
    return true;
}

template<class int_vector>
void append_zero_symbol(int_vector& text)
{
    text.resize(text.size()+1);
    text[text.size()-1] = 0;
}


template<class t_index>
void construct(t_index& idx, std::string file, uint8_t num_bytes=0)
{
    tMSS file_map;
    cache_config config;
    if (is_ram_file(file)) {
        config.dir = "@";
    }
    construct(idx, file, config, num_bytes);
}

template<class t_index, class t_data>
void construct_im(t_index& idx, t_data data, uint8_t num_bytes=0)
{
    std::string tmp_file = ram_file_name(util::to_string(util::pid())+"_"+util::to_string(util::id()));
    store_to_file(data, tmp_file);
    construct(idx, tmp_file, num_bytes);
    ram_fs::remove(tmp_file);
}

//! Constructs an index object of type t_index for a text stored on disk.
/*!
 * \param idx       	t_index object.  Any sdsl suffix array of suffix tree.
 * \param file      	Name of the text file. The representation of the file
 *                  	is dependent on the next parameter.
 * \
 * \param num_bytes 	If `num_bytes` equals 0, the file format is a serialized
 *				    	int_vector<>. Otherwise the file is interpreted as sequence
 *                  	of `num_bytes`-byte integer stored in big endian order.
 */
template<class t_index>
void construct(t_index& idx, const std::string& file, cache_config& config, uint8_t num_bytes=0)
{
    // delegate to CSA or CST construction
    typename t_index::index_category 		index_tag;
    construct(idx, file, config, num_bytes, index_tag);
}

// Specialization for WTs
template<class t_index>
void construct(t_index& idx, const std::string& file, cache_config& config, uint8_t num_bytes, wt_tag)
{
    auto event = memory_monitor::event("construct wavelet tree");
    int_vector<t_index::alphabet_category::WIDTH> text;
    load_vector_from_file(text, file, num_bytes);
    std::string tmp_key = util::to_string(util::pid())+"_"+util::to_string(util::id());
    std::string tmp_file_name = cache_file_name(tmp_key, config);
    store_to_file(text, tmp_file_name);
    util::clear(text);
    {
        int_vector_buffer<t_index::alphabet_category::WIDTH> text_buf(tmp_file_name);
        t_index tmp(text_buf, text_buf.size());
        idx.swap(tmp);
    }
    sdsl::remove(tmp_file_name);
}

// Specialization for CSAs
//! SA and ISA samples of a CSA in one pass over the SA cache file
//! (DatasetTrace, 2026-12-06).
/*! Writes the same KEY_SAMPLED_SA and KEY_SAMPLED_ISA files as the
 *  _sa_order_sampling(config) and _isa_sampling(config) constructors plus the
 *  ISA width conversion construct() used to do. Those read the SA file
 *  (~5 bytes per text byte) twice through int_vector_buffer, mostly on one
 *  thread: 20 minutes for a 185 GB shard. Here OpenMP threads decode it from
 *  a read-only mmap in chunks. Chunk boundaries fall on multiples of
 *  64 * sa_dens SA positions, so no two threads write the same 64-bit word
 *  of the packed SA samples; ISA samples go to a 64-bit array first (distinct
 *  entries, since the SA is a permutation) and are packed afterwards in
 *  64-entry aligned blocks.
 */
template<class t_index>
void sample_sa_isa_one_pass(cache_config& config)
{
    auto start_time = std::chrono::high_resolution_clock::now();
    auto event = memory_monitor::event("sample SA and ISA");
    typedef _sa_order_sampling<t_index, 0> sa_sample_t;
    typedef _isa_sampling<t_index, 0> isa_sample_t;
    const uint64_t sa_dens = sa_sample_t::sample_dens, isa_dens = isa_sample_t::sample_dens;
    const std::string sa_file = cache_file_name(conf::KEY_SA, config);
    uint64_t n, w;
    {
        int_vector_buffer<> sa_buf(sa_file);
        n = sa_buf.size();
        w = sa_buf.width();
    }
    if (n == 0 || w == 0 || w > 57) {
        throw std::runtime_error("sample_sa_isa_one_pass: unsupported SA file " + sa_file +
                                 " (n=" + std::to_string(n) + ", width=" + std::to_string(w) + ")");
    }
    const int fd = open(sa_file.c_str(), O_RDONLY);
    struct stat st;
    if (fd < 0 || fstat(fd, &st) != 0) throw std::runtime_error("cannot open " + sa_file);
    const uint64_t header = 9;  // int_vector<0>: size in bits (8 bytes) + width (1 byte)
    if ((uint64_t)st.st_size < header + (n * w + 7) / 8) throw std::runtime_error("short SA file " + sa_file);
    void* map = mmap(nullptr, st.st_size, PROT_READ, MAP_PRIVATE, fd, 0);
    close(fd);
    if (map == MAP_FAILED) throw std::runtime_error("cannot mmap " + sa_file);
    madvise(map, st.st_size, MADV_SEQUENTIAL);
    const uint8_t* data = (const uint8_t*)map + header;
    const uint64_t data_len = (uint64_t)st.st_size - header;
    const uint64_t mask = (1ULL << w) - 1;
    // 8 bytes from the entry's first byte hold all w + (pos & 7) <= 64 bits
    // (little-endian, as sdsl writes them). Near the end of the file only the
    // bytes that exist are read.
    auto get = [&](uint64_t i) -> uint64_t {
        const uint64_t pos = i * w, byte = pos >> 3;
        uint64_t v = 0;
        if (byte + 8 <= data_len) std::memcpy(&v, data + byte, 8);
        else std::memcpy(&v, data + byte, data_len - byte);
        return (v >> (pos & 7)) & mask;
    };

    sa_sample_t sa_sample;
    sa_sample.width(bits::hi(n) + 1);
    sa_sample.resize((n + sa_dens - 1) / sa_dens);
    std::vector<uint64_t> isa_tmp((n - 1) / isa_dens + 1, 0);
    int_vector<0>& sa_ref = static_cast<int_vector<0>&>(sa_sample);
    const uint64_t chunk = 64 * sa_dens * 1024;
    const int64_t chunks = (int64_t)((n + chunk - 1) / chunk);
#pragma omp parallel for schedule(dynamic, 1)
    for (int64_t c = 0; c < chunks; ++c) {
        const uint64_t b = (uint64_t)c * chunk, e = std::min(n, b + chunk);
        for (uint64_t i = b; i < e; ++i) {
            const uint64_t v = get(i);
            if (i % sa_dens == 0) sa_ref[i / sa_dens] = v;
            if (v % isa_dens == 0) isa_tmp[v / isa_dens] = i;
        }
        // Drop this chunk's pages (only whole pages inside it): read once,
        // they would otherwise stay mapped and count as resident memory
        // (about 4-5 bytes per text byte) until the munmap below.
        const uint64_t pg = (uint64_t)sysconf(_SC_PAGESIZE);
        const uint64_t lo = (header + b * w / 8 + pg - 1) / pg * pg;
        const uint64_t hi = (header + e * w / 8) / pg * pg;
        if (hi > lo) madvise((uint8_t*)map + lo, hi - lo, MADV_DONTNEED);
    }
    munmap(map, st.st_size);
    store_to_cache(sa_sample, conf::KEY_SAMPLED_SA, config);
    register_cache_file(conf::KEY_SAMPLED_SA, config);
    {
        std::chrono::duration<double> d = std::chrono::high_resolution_clock::now() - start_time;
        std::cout << "Step 6 (sampling SA, one pass with ISA): Done. Took " << d.count() << " seconds" << std::endl;
    }

    auto t7 = std::chrono::high_resolution_clock::now();
    isa_sample_t isa_sample;
    isa_sample.width(bits::hi(n) + 1);
    isa_sample.resize(isa_tmp.size());
    int_vector<0>& isa_ref = static_cast<int_vector<0>&>(isa_sample);
    const int64_t blocks = (int64_t)((isa_tmp.size() + 65535) / 65536);
#pragma omp parallel for schedule(static)
    for (int64_t k = 0; k < blocks; ++k) {
        const uint64_t b = (uint64_t)k * 65536, e = std::min<uint64_t>(isa_tmp.size(), b + 65536);
        for (uint64_t j = b; j < e; ++j) isa_ref[j] = isa_tmp[j];
    }
    std::vector<uint64_t>().swap(isa_tmp);
    store_to_cache(isa_sample, conf::KEY_SAMPLED_ISA, config);
    register_cache_file(conf::KEY_SAMPLED_ISA, config);
    std::chrono::duration<double> d = std::chrono::high_resolution_clock::now() - t7;
    std::cout << "Step 7 (sample ISA, packing): Done. Took " << d.count() << " seconds" << std::endl;
}

template<class t_index>
void construct(t_index& idx, const std::string& file, cache_config& config, uint8_t num_bytes, csa_tag)
{
    auto event = memory_monitor::event("construct CSA");
    const char* KEY_TEXT = key_text_trait<t_index::alphabet_category::WIDTH>::KEY_TEXT;
    typedef int_vector<t_index::alphabet_category::WIDTH> text_type;
    {
        auto event = memory_monitor::event("parse input text");
        // (1) prepare text
        if (!cache_file_exists(KEY_TEXT, config)) {
            text_type text;
            load_vector_from_file(text, file, num_bytes);
            if (contains_no_zero_symbol(text, file)) {
                append_zero_symbol(text);
                store_to_cache(text,KEY_TEXT, config);
            }
        }
        register_cache_file(KEY_TEXT, config);
    }
    {
        // (2) construct SA
        auto event = memory_monitor::event("SA");
        if (!cache_file_exists(conf::KEY_SA, config)) {
            construct_sa<t_index::alphabet_category::WIDTH>(config);
        }
        register_cache_file(conf::KEY_SA, config);
    }
    {
        // (3) construct BWT
        auto event = memory_monitor::event("BWT");
        if (!cache_file_exists(conf::KEY_BWT, config)) {
            construct_bwt<t_index::alphabet_category::WIDTH>(config);
        }
        register_cache_file(conf::KEY_BWT, config);
    }
    {
        // (6, 7) sample SA and ISA
        if (!(cache_file_exists(conf::KEY_SAMPLED_SA, config) && cache_file_exists(conf::KEY_SAMPLED_ISA, config))) {
            sample_sa_isa_one_pass<t_index>(config);
        }
    }
    {
        // put things together into .fm9
        auto event = memory_monitor::event("construct CSA");
        t_index tmp(config);
        idx.swap(tmp);
    }
    if (config.delete_files) {
        auto event = memory_monitor::event("delete temporary files");
        util::delete_all_files(config.file_map);
    }
}

// Specialization for CSTs
template<class t_index>
void construct(t_index& idx, const std::string& file, cache_config& config, uint8_t num_bytes, cst_tag)
{
    auto event = memory_monitor::event("construct CST");
    const char* KEY_TEXT = key_text_trait<t_index::alphabet_category::WIDTH>::KEY_TEXT;
    const char* KEY_BWT  = key_bwt_trait<t_index::alphabet_category::WIDTH>::KEY_BWT;
    csa_tag csa_t;
    {
        // (1) check, if the compressed suffix array is cached
        typename t_index::csa_type csa;
        if (!cache_file_exists(std::string(conf::KEY_CSA)+"_"+util::class_to_hash(csa), config)) {
            cache_config csa_config(false, config.dir, config.id, config.file_map);
            construct(csa, file, csa_config, num_bytes, csa_t);
            auto event = memory_monitor::event("store CSA");
            config.file_map = csa_config.file_map;
            store_to_cache(csa,std::string(conf::KEY_CSA)+"_"+util::class_to_hash(csa), config);
        }
        register_cache_file(std::string(conf::KEY_CSA)+"_"+util::class_to_hash(csa), config);
    }
    {
        // (2) check, if the longest common prefix array is cached
        auto event = memory_monitor::event("LCP");
        register_cache_file(KEY_TEXT, config);
        register_cache_file(KEY_BWT, config);
        register_cache_file(conf::KEY_SA, config);
        if (!cache_file_exists(conf::KEY_LCP, config)) {
            if (t_index::alphabet_category::WIDTH==8) {
                construct_lcp_semi_extern_PHI(config);
            } else {
                construct_lcp_PHI<t_index::alphabet_category::WIDTH>(config);
            }
        }
        register_cache_file(conf::KEY_LCP, config);
    }
    {
        auto event = memory_monitor::event("CST");
        t_index tmp(config);
        tmp.swap(idx);
    }
    if (config.delete_files) {
        auto event = memory_monitor::event("delete temporary files");
        util::delete_all_files(config.file_map);
    }
}

} // end namespace sdsl
#endif
