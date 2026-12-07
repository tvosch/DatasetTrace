/**
 * cpp_engine.h — FM-index query engine (header-only implementation).
 *
 * Wraps SDSL's compressed suffix arrays (csa_wt) to support three operations:
 *   find()            — backward search; returns the SA interval for a query string.
 *   count()           — number of occurrences of a query string in the corpus.
 *   get_doc_by_rank() — retrieve the document at a given SA rank, with context.
 *
 * Each Engine instance manages one or more FMIndexShards.  Shards are searched
 * in parallel (one std::thread per shard) and results are aggregated.
 *
 * Compile with:
 *   c++ -std=c++17 -O3 -shared -fPIC \
 *       $(python3 -m pybind11 --includes) \
 *       src/cpp_engine.cpp \
 *       -o src/cpp_engine$(python3-config --extension-suffix) \
 *       -I../../sdsl/include -L../../sdsl/lib \
 *       -lsdsl -ldivsufsort -ldivsufsort64 -pthread
 *   (run from infini-gram-mini/infini-gram-mini/engine/)
 */

#pragma once

#include <sdsl/suffix_arrays.hpp>

#include <algorithm>
#include <atomic>
#include <cassert>
#include <stdexcept>
#include <cstddef>
#include <cstdio>
#include <cstdlib>
#include <fcntl.h>
#include <filesystem>
#include <functional>
#include <fstream>
#include <mutex>
#include <string>
#include <sys/mman.h>
#include <sys/stat.h>
#include <sys/sysmacros.h>
#include <thread>
#include <unistd.h>
#include <vector>

namespace fs = std::filesystem;

// FM-index type: wavelet-tree compressed suffix array with RRR-compressed BWT.
// SA / ISA sampling densities trade locate/extract speed against index size.
// They must match the values the index was built with
// (indexing/cpp/indexing.cpp; recorded in each shard's manifest.json). The
// files do not store them, so a mismatch would load and silently return wrong
// positions and text; check_sampling() refuses such an index instead.
// 64/128 since 2026-12-04; indexes built before then are 32/64.
#ifndef FM_SA_DENS
#define FM_SA_DENS 64
#endif
#ifndef FM_ISA_DENS
#define FM_ISA_DENS 128
#endif
using index_t = sdsl::csa_wt<sdsl::wt_huff<sdsl::rrr_vector<127>>, FM_SA_DENS, FM_ISA_DENS>;

/**
 * Throw if `idx` was not built with FM_SA_DENS / FM_ISA_DENS: sdsl stores
 * ceil(n / dens) samples of each kind, so the counts give the densities away.
 */
inline void check_sampling(const index_t& idx, const std::string& path) {
    const std::size_t n = idx.size();
    if (n == 0) return;
    const std::size_t sa_want = (n + FM_SA_DENS - 1) / FM_SA_DENS;
    const std::size_t isa_want = (n + FM_ISA_DENS - 1) / FM_ISA_DENS;
    const std::size_t sa_have = idx.sa_sample.size(), isa_have = idx.isa_sample.size();
    if (sa_have != sa_want || isa_have != isa_want) {
        const auto dens = [n](std::size_t have) {
            return have ? std::to_string((n + have - 1) / have) : std::string("?");
        };
        throw std::runtime_error(
            path + " was built with SA/ISA sampling about " + dens(sa_have) + "/" + dens(isa_have) +
            ", but this engine is compiled for " + std::to_string(FM_SA_DENS) + "/" +
            std::to_string(FM_ISA_DENS) + ". Rebuild the index or the engine (-DFM_SA_DENS, -DFM_ISA_DENS).");
    }
}

/**
 * madvise(advice) every mapping of the given files in this process; returns
 * how many mappings were advised.
 *
 * Why: on a page fault in a file mapping the kernel also reads the pages
 * around it, up to the device's read_ahead_kb (4 MB on Snellius). FM-index
 * queries touch scattered 4 KB pages, so once the index is bigger than the
 * page cache almost all of that is wasted and evicts useful pages: serving
 * benchmark job 30191077 (205 GB index, 24 GB memory) read 7 GB/s from NVMe
 * for 0.5 queries/s. MADV_RANDOM turns the read-around off.
 */
inline std::size_t madvise_files(const std::vector<std::string>& paths, int advice) {
    std::vector<std::pair<dev_t, ino_t>> ids;
    for (const auto& p : paths) {
        struct stat st{};
        if (stat(p.c_str(), &st) == 0) ids.emplace_back(st.st_dev, st.st_ino);
    }
    std::ifstream maps("/proc/self/maps");
    std::string line;
    std::size_t advised = 0;
    while (std::getline(maps, line)) {
        unsigned long lo, hi, off, ino;
        unsigned maj, mnr;
        char perms[8];
        if (std::sscanf(line.c_str(), "%lx-%lx %7s %lx %x:%x %lu", &lo, &hi, perms, &off, &maj, &mnr, &ino) != 7)
            continue;
        const dev_t dev = makedev(maj, mnr);
        for (const auto& id : ids) {
            if (id.first == dev && id.second == (ino_t)ino) {
                if (madvise(reinterpret_cast<void*>(lo), hi - lo, advice) == 0) ++advised;
                break;
            }
        }
    }
    return advised;
}

// ---------------------------------------------------------------------------
// Data structures
// ---------------------------------------------------------------------------

/**
 * All data for one index shard.
 *
 * data_index / meta_index are heap-allocated SDSL objects whose internal
 * memory is managed by SDSL itself (either heap or mmap, depending on how
 * they were loaded).  They must always be released with `delete`.
 *
 * data_offset / meta_offset are memory-mapped arrays of uint64 values, one
 * per document, storing the byte offset of each document start in the corpus.
 * They must be released with munmap(ptr, size_bytes).
 */
struct FMIndexShard {
    index_t*  data_index;
    std::size_t*   data_offset;
    std::size_t    data_offset_size;  ///< bytes mapped for data_offset (for munmap)

    index_t*  meta_index;             ///< null if get_metadata == false
    std::size_t*   meta_offset;       ///< null if get_metadata == false
    std::size_t    meta_offset_size;  ///< bytes mapped for meta_offset (for munmap)

    std::size_t    doc_cnt;           ///< number of documents in this shard
};

/**
 * Result of a find() query.
 * segment_by_shard[s] = [lo, hi): half-open interval in the SA of shard s.
 */
struct FindResult {
    std::size_t cnt;
    std::vector<std::pair<std::size_t, std::size_t>> segment_by_shard;
};

/** Result of a count() query. */
struct CountResult {
    std::size_t count;
};

/** Result of a get_doc_by_rank() query. */
struct DocResult {
    std::size_t doc_ix;       ///< global (cross-shard) document index
    std::size_t doc_len;      ///< full document length in bytes
    std::size_t disp_len;     ///< bytes in the displayed context window
    std::size_t needle_offset;///< byte offset of the query within the context window
    std::string metadata;     ///< JSON string with source path + per-doc fields
    std::string text;         ///< UTF-8 text of the context window
};

// ---------------------------------------------------------------------------
// Engine
// ---------------------------------------------------------------------------

class Engine {
public:

    /**
     * Load one or more index shards and prepare for querying.
     *
     * @param index_dirs   Paths to shard directories (each must contain data.fm9,
     *                     data_offset, and optionally meta.fm9 / meta_offset).
     * @param load_to_ram  If true, copy the FM-index into RAM; otherwise use mmap.
     * @param get_metadata If true, also load the metadata index.
     */
    Engine(const std::vector<std::string> index_dirs, bool load_to_ram, bool get_metadata)
        : _load_to_ram(load_to_ram), _get_metadata(get_metadata)
    {
        for (const auto& index_dir : index_dirs) {
            assert(fs::exists(index_dir));

            // --- Data FM-index ---
            auto* data_index = new index_t();
            const std::string data_index_path = index_dir + "/data.fm9";
            if (_load_to_ram) {
                sdsl::load_from_file(*data_index, data_index_path);
            } else {
                sdsl::load_from_file_(*data_index, data_index_path);
            }
            check_sampling(*data_index, data_index_path);

            // --- Data offset table (mmap'd uint64 array, one entry per document) ---
            const std::string data_offset_path = index_dir + "/data_offset";
            int data_fd = open(data_offset_path.c_str(), O_RDONLY);
            assert(data_fd >= 0);
            const off_t data_offset_size = lseek(data_fd, 0, SEEK_END);
            assert(data_offset_size > 0);
            auto* data_offset = static_cast<std::size_t*>(
                mmap(nullptr, data_offset_size, PROT_READ, MAP_PRIVATE, data_fd, 0));
            assert(data_offset != MAP_FAILED);
            close(data_fd);  // fd can be closed once mmap is established

            const std::size_t doc_cnt = data_offset_size / sizeof(std::size_t);

            // --- Metadata FM-index (optional) ---
            index_t*     meta_index       = nullptr;
            std::size_t* meta_offset      = nullptr;
            std::size_t  meta_offset_size = 0;

            if (_get_metadata) {
                meta_index = new index_t();
                const std::string meta_index_path = index_dir + "/meta.fm9";
                if (_load_to_ram) {
                    sdsl::load_from_file(*meta_index, meta_index_path);
                } else {
                    sdsl::load_from_file_(*meta_index, meta_index_path);
                }
                check_sampling(*meta_index, meta_index_path);

                const std::string meta_offset_path = index_dir + "/meta_offset";
                int meta_fd = open(meta_offset_path.c_str(), O_RDONLY);
                assert(meta_fd >= 0);
                meta_offset_size = lseek(meta_fd, 0, SEEK_END);
                assert(meta_offset_size > 0);
                meta_offset = static_cast<std::size_t*>(
                    mmap(nullptr, meta_offset_size, PROT_READ, MAP_PRIVATE, meta_fd, 0));
                assert(meta_offset != MAP_FAILED);
                close(meta_fd);
            }

            _shards.push_back(FMIndexShard{
                data_index, data_offset, static_cast<std::size_t>(data_offset_size),
                meta_index, meta_offset, meta_offset_size,
                doc_cnt,
            });
        }

        _num_shards = _shards.size();
        assert(_num_shards > 0);

        // mmap mode: no read-around on the index files (see madvise_files).
        // INFINIGRAM_MADVISE=normal keeps the kernel default.
        if (!_load_to_ram) {
            const char* env = std::getenv("INFINIGRAM_MADVISE");
            const std::string mode = env ? env : "random";
            if (mode == "random") {
                std::vector<std::string> paths;
                for (const auto& dir : index_dirs) {
                    paths.push_back(dir + "/data.fm9");
                    paths.push_back(dir + "/data_offset");
                    if (_get_metadata) {
                        paths.push_back(dir + "/meta.fm9");
                        paths.push_back(dir + "/meta_offset");
                    }
                }
                _madvised_mappings = madvise_files(paths, MADV_RANDOM);
            } else if (mode != "normal") {
                throw std::runtime_error("INFINIGRAM_MADVISE must be 'random' or 'normal', got '" + mode + "'");
            }
        }
    }

    /** Number of index mappings marked MADV_RANDOM (0 in RAM mode or with INFINIGRAM_MADVISE=normal). */
    std::size_t madvised_mappings() const { return _madvised_mappings; }

    ~Engine() {
        for (auto& shard : _shards) {
            // In RAM mode the SDSL objects own heap memory; delete is correct.
            // In mmap mode load_from_file_() backs the SDSL internals with mmap'd
            // regions.  Calling delete would invoke SDSL's destructor which tries
            // to free() those regions, causing "free(): invalid pointer".  We skip
            // delete in that case and let the OS reclaim the mmap on process exit.
            if (_load_to_ram) {
                delete shard.data_index;
            }

            munmap(shard.data_offset, shard.data_offset_size);

            if (_get_metadata) {
                if (_load_to_ram) {
                    delete shard.meta_index;
                }
                munmap(shard.meta_offset, shard.meta_offset_size);
            }
        }
    }

    // Disable copy (shards hold raw pointers / mmap regions).
    Engine(const Engine&)            = delete;
    Engine& operator=(const Engine&) = delete;

    // ------------------------------------------------------------------
    // Public query API
    // ------------------------------------------------------------------

    /**
     * Find the suffix-array interval [lo, hi) for each shard where *query* occurs.
     * Shards are searched in parallel.  An empty query matches the whole corpus.
     */
    FindResult find(const std::string query) const {
        std::vector<std::pair<std::size_t, std::size_t>> segment_by_shard(_num_shards);

        if (query.empty()) {
            // Empty query matches everything; interval spans the entire SA.
            for (std::size_t s = 0; s < _num_shards; ++s) {
                segment_by_shard[s] = {0, _shards[s].data_index->size()};
            }
        } else {
            std::vector<std::thread> threads;
            threads.reserve(_num_shards);
            for (std::size_t s = 0; s < _num_shards; ++s) {
                threads.emplace_back(&Engine::_find_thread, this, s, &query, &segment_by_shard[s]);
            }
            for (auto& t : threads) {
                t.join();
            }
        }

        std::size_t cnt = 0;
        for (std::size_t s = 0; s < _num_shards; ++s) {
            assert(segment_by_shard[s].first <= segment_by_shard[s].second);
            cnt += segment_by_shard[s].second - segment_by_shard[s].first;
        }

        return FindResult{.cnt = cnt, .segment_by_shard = segment_by_shard};
    }

    /** Count occurrences of *query* across the entire corpus. */
    CountResult count(const std::string& query) const {
        return CountResult{.count = find(query).cnt};
    }

    /**
     * find() that stops once *want* occurrences are found, for a search that
     * shows only the first few documents. Shards are searched in rounds,
     * each round's shards in parallel: first *first_round* shards, then as
     * many as the hit rate so far says are needed for the rest, twice over
     * (all remaining shards if nothing was found yet). The shard order starts
     * at a shard picked by a hash of the query, so that different queries
     * spread over the shards. Shards not searched get an empty segment, so
     * cnt is a lower bound unless every shard was searched; exact counts
     * need find(). Common queries touch a few shards instead of all; rare
     * and absent ones are searched everywhere, in up to a few rounds.
     */
    FindResult find_first(const std::string& query, const std::size_t want,
                          const std::size_t first_round) const {
        if (query.empty() || want == 0 || first_round == 0 || first_round >= _num_shards) {
            _early_stats[0]++;
            _early_stats[1] += _num_shards;
            return find(query);
        }
        std::vector<std::pair<std::size_t, std::size_t>> segment_by_shard(_num_shards, {0, 0});
        const std::size_t start = std::hash<std::string>{}(query) % _num_shards;
        std::size_t done = 0, cnt = 0, round = first_round;
        while (done < _num_shards) {
            const std::size_t b = std::min(round, _num_shards - done);
            std::vector<std::thread> threads;
            threads.reserve(b);
            for (std::size_t i = done; i < done + b; ++i) {
                const std::size_t s = (start + i) % _num_shards;
                threads.emplace_back(&Engine::_find_thread, this, s, &query, &segment_by_shard[s]);
            }
            for (auto& t : threads) t.join();
            for (std::size_t i = done; i < done + b; ++i) {
                const auto& seg = segment_by_shard[(start + i) % _num_shards];
                cnt += seg.second - seg.first;
            }
            done += b;
            if (cnt >= want) break;
            round = cnt == 0 ? _num_shards - done
                             : std::max<std::size_t>(1, (2 * (want - cnt) * done + cnt - 1) / cnt);
        }
        _early_stats[0]++;
        _early_stats[1] += done;
        return FindResult{.cnt = cnt, .segment_by_shard = segment_by_shard};
    }

    /** find_first calls since the engine was loaded: {calls, shards searched in total}. */
    std::vector<std::size_t> early_stats() const {
        return {_early_stats[0].load(), _early_stats[1].load()};
    }

    /**
     * find() for long queries with a shorter chain of dependent steps; same
     * result as find(query) for every query (exact, not a heuristic).
     *
     * Why: find() does one backward-search step per byte, each waiting for
     * the previous one, and with the index on disk each step is several page
     * reads. A 1,024-byte query is a chain of 1,024 such steps in the shard
     * that holds the text, although after ~50 bytes there is usually one
     * match left (long_query_profile, jobs 30232254/30232257).
     *
     * How, per shard (shards in parallel, as in find):
     *  1. Cut the query into k = min(ceil(len / piece_len), kMaxSplitPieces)
     *     pieces of about equal length. Backward-search the last piece. Shards without it stop here
     *     after as many steps as find() would have taken.
     *  2. Backward-search the other k-1 pieces in parallel threads.
     *  3. Take the piece with the fewest matches. If it has more than
     *     max_candidates, finish like find(): continue the backward search
     *     from the last piece's interval over the rest of the query.
     *  4. Otherwise, for each candidate occurrence of that piece, locate its
     *     text position p (SA sample, <= FM_SA_DENS LF steps), so the query
     *     would start at q = p - offset. The query occurs at q iff for every
     *     piece j, ISA[q + offset_j] lies in piece j's interval, i.e. the
     *     suffix at q + offset_j starts with piece j. Each ISA lookup (ISA
     *     sample, <= FM_ISA_DENS LF steps) runs in its own thread.
     *  5. The ranks ISA[q] of the confirmed q form the query's SA interval.
     * An LF step is one wavelet-tree traversal; a backward-search step is
     * two (rank at both interval ends).
     *
     * Queries shorter than 2 * piece_len, and piece_len 0, go to find().
     */
    FindResult find_split(const std::string& query, const std::size_t piece_len,
                          const std::size_t max_candidates) const {
        const std::size_t len = query.size();
        if (piece_len == 0 || len < 2 * piece_len) {
            _split_stats[0].fetch_add(1, std::memory_order_relaxed);
            return find(query);
        }
        // At most kMaxSplitPieces pieces (longer queries get longer pieces):
        // a shard runs up to k - 1 + max_candidates * k threads.
        const std::size_t k = std::min((len + piece_len - 1) / piece_len, kMaxSplitPieces);
        std::vector<std::size_t> off(k + 1);
        for (std::size_t j = 0; j <= k; ++j) off[j] = j * len / k;

        std::vector<std::pair<std::size_t, std::size_t>> segment_by_shard(_num_shards);
        std::vector<std::thread> threads;
        threads.reserve(_num_shards);
        for (std::size_t s = 0; s < _num_shards; ++s) {
            threads.emplace_back(&Engine::_find_split_thread, this, s, &query, &off,
                                 max_candidates, &segment_by_shard[s]);
        }
        for (auto& t : threads) t.join();

        std::size_t cnt = 0;
        for (const auto& seg : segment_by_shard) cnt += seg.second - seg.first;
        return FindResult{.cnt = cnt, .segment_by_shard = segment_by_shard};
    }

    /**
     * How find_split calls ended, since the engine was loaded: {short (went
     * to find), shard searches that verified candidates, shard searches that
     * fell back to a full backward search, shards where a piece was absent}.
     */
    std::vector<std::size_t> split_stats() const {
        std::vector<std::size_t> out;
        for (const auto& c : _split_stats) out.push_back(c.load());
        return out;
    }

    /**
     * Retrieve the document that contains the occurrence at position *rank*
     * in the suffix array of shard *s*, together with a context window.
     *
     * @param s           Shard index (must be < num_shards).
     * @param rank        Position in the suffix array of shard s.
     * @param needle_len  Byte length of the query string.
     * @param max_ctx_len Maximum context bytes on each side of the needle.
     */
    DocResult get_doc_by_rank(
        const std::size_t s,
        const std::size_t rank,
        const std::size_t needle_len,
        const std::size_t max_ctx_len) const
    {
        assert(s < _num_shards);
        const auto& shard = _shards[s];
        assert(rank < shard.data_index->size());

        // Map the SA rank to a corpus byte position.
        const std::size_t ptr = (*shard.data_index)[rank];

        // Binary search over the document offset table to find which document
        // contains byte position ptr.
        std::size_t lo = 0, hi = shard.doc_cnt;
        while (hi - lo > 1) {
            std::size_t mid = (lo + hi) >> 1;
            if (_doc_ix_to_ptr(shard, mid) <= ptr) {
                lo = mid;
            } else {
                hi = mid;
            }
        }
        const std::size_t local_doc_ix = lo;

        // Compute global document index by summing doc counts from earlier shards.
        std::size_t doc_ix = local_doc_ix;
        for (std::size_t i = 0; i < s; ++i) {
            doc_ix += _shards[i].doc_cnt;
        }

        // Document byte range (skip the leading document-separator byte with +1).
        const std::size_t doc_start = _doc_ix_to_ptr(shard, local_doc_ix) + 1;
        const std::size_t doc_end   = _doc_ix_to_ptr(shard, local_doc_ix + 1);
        const std::size_t doc_len   = doc_end - doc_start;

        // Context window: up to max_ctx_len bytes on each side of the needle.
        const std::size_t disp_start  = std::max(doc_start, ptr < max_ctx_len ? 0UL : ptr - max_ctx_len);
        const std::size_t disp_end    = std::min(doc_end,   ptr + needle_len + max_ctx_len);
        const std::size_t disp_len    = disp_end - disp_start;
        const std::size_t needle_off  = ptr - disp_start;

        std::string text;
        if (disp_start < disp_end) {
            text = _parallel_extract(s, disp_start, disp_end, /*is_meta=*/false);
        }

        std::string metadata;
        if (_get_metadata) {
            const std::size_t meta_start = _doc_ix_to_meta_ptr(shard, local_doc_ix);
            // -1: exclude trailing '\n' written by the indexer
            const std::size_t meta_end   = _doc_ix_to_meta_ptr(shard, local_doc_ix + 1) - 1;
            if (meta_start < meta_end) {
                metadata = _parallel_extract(s, meta_start, meta_end, /*is_meta=*/true);
            }
        }

        return DocResult{
            .doc_ix        = doc_ix,
            .doc_len       = doc_len,
            .disp_len      = disp_len,
            .needle_offset = needle_off,
            .metadata      = metadata,
            .text          = text,
        };
    }

private:

    // ------------------------------------------------------------------
    // Internal helpers
    // ------------------------------------------------------------------

    /** Worker thread: run backward search for *query* in shard *s*. */
    void _find_thread(
        const std::size_t s,
        const std::string* const query,
        std::pair<std::size_t, std::size_t>* const segment) const
    {
        std::size_t lo = 0, hi = 0;
        sdsl::backward_search(
            *_shards[s].data_index,
            0, _shards[s].data_index->size() - 1,
            query->begin(), query->end(),
            lo, hi);
        segment->first  = lo;
        segment->second = hi + 1;  // convert to half-open [lo, hi)
    }

    /**
     * Backward-search bytes [b, e) starting from the closed SA interval
     * [l, r] (sdsl convention: empty when r + 1 == l). Stops when the
     * interval is empty or *stop is set. Returns true if non-empty.
     */
    static bool _bs(const index_t& csa, const char* b, const char* e,
                    std::size_t& l, std::size_t& r, const std::atomic<bool>* stop) {
        while (b < e && r + 1 - l > 0) {
            if (stop && stop->load(std::memory_order_relaxed)) return false;
            --e;
            sdsl::backward_search(csa, l, r, (index_t::char_type)*e, l, r);
        }
        return r + 1 - l > 0;
    }

    /** Worker thread: find_split for shard *s* (see find_split). */
    void _find_split_thread(
        const std::size_t s,
        const std::string* const query,
        const std::vector<std::size_t>* const offsets,
        const std::size_t max_candidates,
        std::pair<std::size_t, std::size_t>* const segment) const
    {
        const index_t& csa = *_shards[s].data_index;
        const std::vector<std::size_t>& off = *offsets;
        const char* q = query->data();
        const std::size_t len = query->size(), k = off.size() - 1, n = csa.size();
        *segment = {0, 0};

        // 1. Last piece.
        std::vector<std::size_t> L(k, 0), R(k, n - 1);
        if (!_bs(csa, q + off[k - 1], q + off[k], L[k - 1], R[k - 1], nullptr)) return;

        // 2. The other pieces, in parallel; stop all once one is absent.
        std::atomic<bool> absent{false};
        {
            std::vector<std::thread> ts;
            ts.reserve(k - 1);
            for (std::size_t j = 0; j + 1 < k; ++j) {
                ts.emplace_back([&, j] {
                    if (!_bs(csa, q + off[j], q + off[j + 1], L[j], R[j], &absent)) absent = true;
                });
            }
            for (auto& t : ts) t.join();
        }
        if (absent) {
            _split_stats[3].fetch_add(1, std::memory_order_relaxed);
            return;
        }

        // 3. Rarest piece; too many candidates -> finish the plain backward search.
        std::size_t rp = 0;
        for (std::size_t j = 1; j < k; ++j)
            if (R[j] + 1 - L[j] < R[rp] + 1 - L[rp]) rp = j;
        const std::size_t cand = R[rp] + 1 - L[rp];
        const auto full = [&] {
            _split_stats[2].fetch_add(1, std::memory_order_relaxed);
            std::size_t l = L[k - 1], r = R[k - 1];
            if (_bs(csa, q, q + off[k - 1], l, r, nullptr)) *segment = {l, r + 1};
        };
        if (cand > max_candidates) return full();

        // 4a. Text position where the query would start, per candidate.
        constexpr std::size_t NONE = static_cast<std::size_t>(-1);
        std::vector<std::size_t> start(cand, NONE);
        {
            std::vector<std::thread> ts;
            for (std::size_t i = 0; i < cand; ++i) {
                ts.emplace_back([&, i] {
                    const std::size_t p = csa[L[rp] + i];
                    // The text is n - 1 bytes (plus the sentinel); the query must fit.
                    if (p >= off[rp] && p - off[rp] + len <= n - 1) start[i] = p - off[rp];
                });
            }
            for (auto& t : ts) t.join();
        }

        // 4b. ISA[start + off_j] in piece j's interval, for all other pieces.
        // isa0[i] = ISA[start_i], the rank of the query occurrence.
        std::vector<std::size_t> isa0(cand, NONE);
        std::vector<char> ok(cand, 1);
        std::mutex ok_mu;
        {
            std::vector<std::thread> ts;
            for (std::size_t i = 0; i < cand; ++i) {
                if (start[i] == NONE) { ok[i] = 0; continue; }
                if (rp == 0) isa0[i] = L[0] + i;
                for (std::size_t j = 0; j < k; ++j) {
                    if (j == rp) continue;
                    ts.emplace_back([&, i, j] {
                        const std::size_t v = csa.isa[start[i] + off[j]];
                        if (j == 0) isa0[i] = v;
                        if (v < L[j] || v > R[j]) {
                            std::lock_guard<std::mutex> g(ok_mu);
                            ok[i] = 0;
                        }
                    });
                }
            }
            for (auto& t : ts) t.join();
        }

        // 5. The confirmed ranks must be one contiguous interval.
        std::size_t lo = NONE, hi = 0, m = 0;
        for (std::size_t i = 0; i < cand; ++i) {
            if (!ok[i]) continue;
            lo = std::min(lo, isa0[i]);
            hi = std::max(hi, isa0[i]);
            ++m;
        }
        if (m == 0) {
            _split_stats[1].fetch_add(1, std::memory_order_relaxed);
            return;
        }
        if (hi - lo + 1 != m) return full();  // cannot happen; be safe
        _split_stats[1].fetch_add(1, std::memory_order_relaxed);
        *segment = {lo, hi + 1};
    }

    /**
     * Extract bytes [start, end) from the FM-index of shard *s*.
     * For ranges >= 100 bytes, spawns up to 10 threads to extract in parallel.
     */
    std::string _parallel_extract(
        std::size_t shard_ix,
        std::size_t start,
        std::size_t end,
        bool is_meta) const
    {
        if (start >= end) return "";

        const std::size_t total = end - start;

        // Below this threshold, single-threaded extraction is faster.
        if (total < 100) {
            return is_meta
                ? sdsl::extract(*_shards[shard_ix].meta_index, start, end - 1)
                : sdsl::extract(*_shards[shard_ix].data_index, start, end - 1);
        }

        const std::size_t num_threads  = std::min(total / 100, std::size_t{10});
        const std::size_t chunk        = (total + num_threads - 1) / num_threads;

        std::vector<std::string> segments(num_threads);
        std::vector<std::thread> threads;
        threads.reserve(num_threads);

        for (std::size_t i = 0; i < num_threads; ++i) {
            const std::size_t chunk_start = start + i * chunk;
            if (chunk_start >= end) {
                break;
            }
            const std::size_t chunk_end = std::min(chunk_start + chunk, end);
            threads.emplace_back(
                &Engine::_extract_thread, this,
                shard_ix, chunk_start, chunk_end, &segments[i], is_meta);
        }
        for (auto& t : threads) {
            t.join();
        }

        std::string result;
        result.reserve(total);
        for (auto& seg : segments) {
            result += seg;
        }
        return result;
    }

    /** Worker thread: extract bytes [start, end) from the FM-index. */
    void _extract_thread(
        std::size_t shard_ix,
        std::size_t start,
        std::size_t end,
        std::string* out,
        bool is_meta) const
    {
        *out = is_meta
            ? sdsl::extract(*_shards[shard_ix].meta_index, start, end - 1)
            : sdsl::extract(*_shards[shard_ix].data_index, start, end - 1);
    }

    /**
     * Return the corpus byte offset of document *doc_ix* in *shard*.
     * For doc_ix == doc_cnt, returns the last valid corpus position.
     */
    inline std::size_t _doc_ix_to_ptr(
        const FMIndexShard& shard, const std::size_t doc_ix) const
    {
        assert(doc_ix <= shard.doc_cnt);
        if (doc_ix == shard.doc_cnt) {
            return shard.data_index->size() - 1;  // exclude terminal '\0'
        }
        return shard.data_offset[doc_ix];
    }

    /**
     * Return the metadata byte offset of document *doc_ix* in *shard*.
     * For doc_ix == doc_cnt, returns the last valid metadata position.
     */
    inline std::size_t _doc_ix_to_meta_ptr(
        const FMIndexShard& shard, const std::size_t doc_ix) const
    {
        assert(doc_ix <= shard.doc_cnt);
        if (doc_ix == shard.doc_cnt) {
            return shard.meta_index->size() - 1;  // exclude terminal '\0'
        }
        return shard.meta_offset[doc_ix];
    }

    // ------------------------------------------------------------------
    // Members
    // ------------------------------------------------------------------

    static constexpr std::size_t kMaxSplitPieces = 16;  ///< see find_split

    std::vector<FMIndexShard> _shards;
    std::size_t               _num_shards;
    std::size_t               _madvised_mappings = 0;
    mutable std::atomic<std::size_t> _split_stats[4] = {};  ///< see split_stats()
    mutable std::atomic<std::size_t> _early_stats[2] = {};  ///< see early_stats()
    bool                      _load_to_ram;
    bool                      _get_metadata;
};
