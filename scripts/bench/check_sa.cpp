/**
 * check_sa.cpp: is the suffix array built by indexing.py correct?
 *
 *   check_sa TEXT_SDSL SA_SDSL [BWT_SDSL|-] [MAX_PRINT=200]
 *
 * TEXT_SDSL / SA_SDSL / BWT_SDSL are indexing.py's cache files
 * (text_data.sdsl, sa_data.sdsl, bwt_data.sdsl) from step 2. Checks:
 *   - permutation: every SA value is < n and occurs once;
 *   - sorted: suffix(SA[i]) < suffix(SA[i+1]) for every adjacent pair;
 *   - BWT (if given): BWT[i] == T[SA[i] - 1] (T[n - 1] when SA[i] == 0).
 * Together these prove SA and BWT are exactly the suffix array and BWT of the
 * text (suffixes are distinct). Only pairs equal over 16 MiB are not ordered;
 * they are counted.
 *
 * Sortedness: suffix(SA[i]) < suffix(SA[i+1]). A pair in the wrong order breaks the
 * FM-index's LF mapping there, so locate/extract walking through it can read
 * text from a different place (audit I7: the merge compares suffixes over at
 * most 1,000 bytes and orders longer matches arbitrarily).
 *
 * Prints one line per wrong pair (up to MAX_PRINT): row, both text positions,
 * and their longest common prefix; then a JSON summary line.
 *
 * Build: g++ -std=c++17 -O3 -fopenmp check_sa.cpp -I<sdsl>/include -L<sdsl>/lib -lsdsl
 */
#include <sdsl/int_vector.hpp>

#include <algorithm>
#include <atomic>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

static constexpr std::size_t MAX_CMP = std::size_t{1} << 24;  // 16 MiB

int main(int argc, char** argv) {
    if (argc < 3) {
        std::fprintf(stderr, "usage: %s TEXT_SDSL SA_SDSL [MAX_PRINT]\n", argv[0]);
        return 1;
    }
    const std::string bwt_path = argc > 3 ? argv[3] : "-";
    const std::size_t max_print = argc > 4 ? std::stoul(argv[4]) : 200;
    sdsl::int_vector<8> text;
    sdsl::int_vector<> sa;
    if (!sdsl::load_from_file(text, argv[1]) || !sdsl::load_from_file(sa, argv[2])) {
        std::fprintf(stderr, "load failed\n");
        return 1;
    }
    const std::size_t n = text.size(), m = sa.size();
    if (m < 2) { std::printf("{\"sa_entries\": %zu}\n", m); return 0; }
    const unsigned char* t = (const unsigned char*)text.data();
    std::fprintf(stderr, "text %zu bytes, sa %zu entries, width %u\n", n, m, (unsigned)sa.width());

    // lcp and order of suffixes a and b; text end compares as smaller.
    auto cmp = [&](std::size_t a, std::size_t b, std::size_t& lcp) {
        lcp = 0;
        while (a + lcp < n && b + lcp < n) {
            if (lcp >= MAX_CMP) return 0;  // equal over MAX_CMP bytes: order not checked
            const std::size_t span = std::min(n - a - lcp, n - b - lcp);
            const std::size_t step = std::min<std::size_t>(span, 4096);
            const int c = std::memcmp(t + a + lcp, t + b + lcp, step);
            if (c != 0) {
                while (t[a + lcp] == t[b + lcp]) ++lcp;
                return t[a + lcp] < t[b + lcp] ? -1 : 1;
            }
            lcp += step;
        }
        return (a + lcp >= n) ? -1 : 1;  // shorter suffix (hit text end) is smaller
    };

    // permutation check: one bit per text position
    std::vector<std::atomic<uint64_t>> seen((n + 63) / 64);
    std::atomic<std::size_t> duplicates{0};
#pragma omp parallel for schedule(static)
    for (std::size_t i = 0; i < m; ++i) {
        const std::size_t a = sa[i];
        if (a >= n) continue;  // counted below
        const uint64_t bit = uint64_t{1} << (a & 63);
        if (seen[a >> 6].fetch_or(bit, std::memory_order_relaxed) & bit) ++duplicates;
    }
    seen = std::vector<std::atomic<uint64_t>>();

    std::atomic<std::size_t> bwt_bad{0};
    bool bwt_checked = false;
    if (bwt_path != "-") {
        sdsl::int_vector<8> bwt;
        if (!sdsl::load_from_file(bwt, bwt_path) || bwt.size() != m) {
            std::fprintf(stderr, "BWT load failed or size != SA size\n");
            return 1;
        }
        bwt_checked = true;
#pragma omp parallel for schedule(static)
        for (std::size_t i = 0; i < m; ++i) {
            const std::size_t a = sa[i];
            if (a >= n) continue;
            if (bwt[i] != t[a ? a - 1 : n - 1]) ++bwt_bad;
        }
    }

    std::atomic<std::size_t> bad{0}, out_of_range{0}, unchecked{0};
    std::vector<std::vector<std::string>> lines(1);
    std::size_t max_lcp_bad = 0, max_lcp_all = 0;
#pragma omp parallel
    {
        std::size_t local_max_bad = 0, local_max_all = 0;
        std::vector<std::string> local;
#pragma omp for schedule(dynamic, 1 << 20)
        for (std::size_t i = 0; i < m - 1; ++i) {
            const std::size_t a = sa[i], b = sa[i + 1];
            if (a >= n || b >= n) { ++out_of_range; continue; }
            std::size_t lcp;
            const int c = cmp(a, b, lcp);
            local_max_all = std::max(local_max_all, lcp);
            if (c == 0) { ++unchecked; continue; }
            if (c > 0) {
                ++bad;
                local_max_bad = std::max(local_max_bad, lcp);
                char buf[160];
                std::snprintf(buf, sizeof buf, "BAD row=%zu sa=%zu next=%zu lcp=%zu", i, a, b, lcp);
                local.emplace_back(buf);
            }
        }
#pragma omp critical
        {
            max_lcp_bad = std::max(max_lcp_bad, local_max_bad);
            max_lcp_all = std::max(max_lcp_all, local_max_all);
            for (auto& s : local) lines[0].push_back(std::move(s));
        }
    }
    auto& v = lines[0];
    std::sort(v.begin(), v.end());
    for (std::size_t i = 0; i < v.size() && i < max_print; ++i) std::printf("%s\n", v[i].c_str());
    const bool ok = m == n && duplicates == 0 && out_of_range == 0 && bad == 0 && bwt_bad == 0;
    std::printf("{\"text_bytes\": %zu, \"sa_entries\": %zu, \"unsorted_pairs\": %zu, "
                "\"out_of_range\": %zu, \"duplicates\": %zu, \"bwt_checked\": %s, \"bwt_mismatches\": %zu, "
                "\"equal_over_16MiB\": %zu, \"max_lcp_unsorted\": %zu, \"max_lcp\": %zu, \"ok\": %s}\n",
                n, m, bad.load(), out_of_range.load(), duplicates.load(), bwt_checked ? "true" : "false",
                bwt_bad.load(), unchecked.load(), max_lcp_bad, max_lcp_all, ok ? "true" : "false");
    return ok ? 0 : 2;
}
