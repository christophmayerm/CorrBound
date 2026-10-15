// corrbound_parallel -- C++ HiGHS timing runner for the CorrBound / LpBound LPs.
//
// Reads pre-exported LPs (one per subquery; JSON format in docs/LP_JSON_FORMAT.md),
// then times LP build + solve with HiGHS:
//   --parallel     all subqueries of a query solved concurrently (OpenMP), one
//                  wall-clock total per (query, run)            -> Table 1 "LP" time
//   --sequential   every subquery solved one after another, build/solve time and
//                  the estimate per (query, run, subquery)      -> parity with Python
//   --full-queries one LP per query (files without the _subq_ suffix)
//
// Based on the LpBound artifact's lpbound_parallel.cpp. The timing methodology is unchanged:
// thread-local warm Highs instance (presolve off, logging off) reused across LPs,
// only the in-memory CSR build + passModel + Highs::run() is inside the
// std::chrono::steady_clock timer (JSON parsing is not), run 0 is a discarded
// warm-up. Changes in this port: benchmark/query ids are discovered from the
// input directory instead of a hard-coded list, a hard-coded query skip became
// --skip, --n-runs is configurable, objective coefficients are read as doubles,
// ns counters are 64-bit, and --sequential writes the estimate (2^objective)
// with full precision under a header that matches the columns.

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <map>
#include <regex>
#include <set>
#include <sstream>
#include <string>
#include <unordered_map>
#include <vector>

#include <omp.h>

#include "Highs.h"
#include <nlohmann/json.hpp>
using json = nlohmann::json;
namespace fs = std::filesystem;

// Thread-local storage for solver instances and memory buffers
thread_local Highs* tl_highs = nullptr;
thread_local std::vector<int> tl_start;
thread_local std::vector<int> tl_index;
thread_local std::vector<double> tl_values;
// Pre-allocated LP vectors to avoid repeated allocations
thread_local std::vector<double> tl_col_cost;
thread_local std::vector<double> tl_col_lower;
thread_local std::vector<double> tl_col_upper;
thread_local std::vector<double> tl_row_lower;
thread_local std::vector<double> tl_row_upper;
thread_local bool tl_initialized = false;

// Initialize thread-local solver and memory buffers
void initialize_thread_local_resources() {
    if (!tl_initialized) {
        tl_highs = new Highs();
        // Set solver options once per thread
        tl_highs->setOptionValue("presolve", "off");
        tl_highs->setOptionValue("output_flag", false);
        tl_highs->setOptionValue("log_to_console", false);
        tl_highs->setOptionValue("write_solution_to_file", false);
        tl_highs->setOptionValue("message_level", 0);

        // Pre-allocate memory buffers with reasonable capacity
        tl_start.reserve(1000);
        tl_index.reserve(10000);
        tl_values.reserve(10000);

        // Pre-allocate LP vectors
        tl_col_cost.reserve(1000);
        tl_col_lower.reserve(1000);
        tl_col_upper.reserve(1000);
        tl_row_lower.reserve(1000);
        tl_row_upper.reserve(1000);

        tl_initialized = true;
    }
}

// One LP as loaded from the four JSON files (in memory, outside any timer).
struct LpData {
    std::vector<std::unordered_map<int, double>> shannon;  // rows: A.h >= 0
    std::vector<std::unordered_map<int, double>> stat;     // rows: 0 <= A.h <= rhs, rhs under key -1
    std::unordered_map<int, std::string> variables;        // idx -> name (only its size is used)
    std::unordered_map<int, double> objective;             // idx -> coefficient (maximize)
};

struct SolveResult {
    double objective;      // log2 of the bound
    bool optimal;
    int64_t build_ns;
    int64_t solve_ns;
};

SolveResult naive_build_and_solve(const LpData& d) {
    const auto& submod_monoton_constraints = d.shannon;
    const auto& stat_constr = d.stat;

    // start build time
    std::chrono::steady_clock::time_point begin_build = std::chrono::steady_clock::now();

    // Ensure thread-local resources are initialized
    initialize_thread_local_resources();

    int num_vars = d.variables.size();
    int num_submod_monoton = submod_monoton_constraints.size();
    int num_stat_constr = stat_constr.size();
    int total_rows = num_submod_monoton + num_stat_constr;

    // Pre-calculate total nonzeros to reserve exact capacity
    int estimated_nonzeros = 0;
    for (const auto& constraint : submod_monoton_constraints) {
        estimated_nonzeros += constraint.size();
    }
    for (const auto& constraint : stat_constr) {
        estimated_nonzeros += constraint.size() - 1;  // -1 for RHS key
    }

    // Clear and reuse existing model
    tl_highs->clearModel();

    HighsLp lp;

    lp.num_col_ = num_vars;
    lp.num_row_ = total_rows;

    lp.offset_ = 0.0;

    // set cost: objective_function map: keys are indices and values are coefficients
    tl_col_cost.clear();
    tl_col_cost.resize(num_vars);
    std::fill(tl_col_cost.begin(), tl_col_cost.end(), 0.0);
    for (const auto& [var_id, coeff] : d.objective) {
        tl_col_cost[var_id] = coeff;  // ids validated at load time
    }
    lp.col_cost_ = tl_col_cost;

    lp.sense_ = ObjSense::kMaximize;

    // Use pre-allocated vectors for bounds
    tl_col_lower.resize(num_vars);
    tl_col_upper.resize(num_vars);
    tl_row_lower.resize(total_rows);
    tl_row_upper.resize(total_rows);

    std::fill(tl_col_lower.begin(), tl_col_lower.end(), 0.0);
    std::fill(tl_col_upper.begin(), tl_col_upper.end(), 1e30);
    std::fill(tl_row_lower.begin(), tl_row_lower.end(), 0.0);
    std::fill(tl_row_upper.begin(), tl_row_upper.end(), 1e30);

    lp.col_lower_ = tl_col_lower;
    lp.col_upper_ = tl_col_upper;
    lp.row_lower_ = tl_row_lower;
    lp.row_upper_ = tl_row_upper;

    // Reserve exact capacity to avoid reallocations during construction
    tl_start.clear();
    tl_index.clear();
    tl_values.clear();
    tl_start.reserve(total_rows + 1);
    tl_index.reserve(estimated_nonzeros);
    tl_values.reserve(estimated_nonzeros);

    lp.a_matrix_.format_ = MatrixFormat::kRowwise;
    tl_start.push_back(0);
    int total_nonzeros = 0;

    // Process submodular monotonicity constraints
    for (const auto& constraint : submod_monoton_constraints) {
        tl_index.reserve(tl_index.size() + constraint.size());
        tl_values.reserve(tl_values.size() + constraint.size());

        for (const auto& [var_id, coeff] : constraint) {
            tl_index.push_back(var_id);
            tl_values.push_back(coeff);
            total_nonzeros++;
        }
        tl_start.push_back(total_nonzeros);
    }

    // Process statistical constraints
    for (int i = 0; i < num_stat_constr; ++i) {
        const auto& constraint = stat_constr[i];
        lp.row_upper_[num_submod_monoton + i] = constraint.at(-1);  // RHS

        int constraint_size = constraint.size() - 1;
        tl_index.reserve(tl_index.size() + constraint_size);
        tl_values.reserve(tl_values.size() + constraint_size);

        for (const auto& [var_id, coeff] : constraint) {
            if (var_id != -1) {
                tl_index.push_back(var_id);
                tl_values.push_back(coeff);
                total_nonzeros++;
            }
        }
        tl_start.push_back(total_nonzeros);
    }

    lp.a_matrix_.start_ = tl_start;
    lp.a_matrix_.index_ = tl_index;
    lp.a_matrix_.value_ = tl_values;

    tl_highs->passModel(lp);

    // end build time
    std::chrono::steady_clock::time_point end_build = std::chrono::steady_clock::now();
    int64_t build_time = std::chrono::duration_cast<std::chrono::nanoseconds>(end_build - begin_build).count();

    // start solve time
    std::chrono::steady_clock::time_point begin_solve = std::chrono::steady_clock::now();

    tl_highs->run();

    const HighsInfo& info = tl_highs->getInfo();

    // end solve time
    std::chrono::steady_clock::time_point end_solve = std::chrono::steady_clock::now();
    int64_t solve_time = std::chrono::duration_cast<std::chrono::nanoseconds>(end_solve - begin_solve).count();

    bool optimal = tl_highs->getModelStatus() == HighsModelStatus::kOptimal;
    return {info.objective_function_value, optimal, build_time, solve_time};
}

// ------------------------------------------------------------------ loading

[[noreturn]] void fail(const std::string& msg) {
    std::cerr << "corrbound_parallel: error: " << msg << std::endl;
    std::exit(1);
}

json read_json(const fs::path& p) {
    std::ifstream f(p);
    if (!f.is_open()) fail("cannot open " + p.string());
    try {
        return json::parse(f);
    } catch (const std::exception& e) {
        fail("cannot parse " + p.string() + ": " + e.what());
    }
}

// suffix is "<q>_subq_<l>" (subquery LP) or "<q>" (full-query LP)
LpData load_lp(const fs::path& dir, const std::string& suffix) {
    LpData d;
    json shannon = read_json(dir / ("shannon_optimized_" + suffix + ".json"));
    json stats = read_json(dir / ("query_stats_ineq_" + suffix + ".json"));
    json vars = read_json(dir / ("query_vars_" + suffix + ".json"));
    json obj = read_json(dir / ("objective_function_" + suffix + ".json"));

    for (const auto& [key, value] : vars.items()) d.variables[std::stoi(key)] = value.get<std::string>();
    const int n = d.variables.size();
    auto check = [&](int idx, const char* what) {
        if (idx < 0 || idx >= n)
            fail(std::string(what) + " of LP " + suffix + " in " + dir.string() + " references variable " +
                 std::to_string(idx) + " but query_vars has " + std::to_string(n) + " entries (ids must be 0..n-1)");
    };
    for (int i = 0; i < n; ++i)
        if (!d.variables.count(i)) fail("query_vars_" + suffix + ".json: variable ids are not 0.." + std::to_string(n - 1));

    for (const auto& [key, value] : obj.items()) {
        int idx = std::stoi(key);
        check(idx, "objective_function");
        d.objective[idx] = value.get<double>();
    }
    for (const auto& constraint : shannon) {
        std::unordered_map<int, double> row;
        for (const auto& [key, value] : constraint.at("variables").items()) {
            int idx = std::stoi(key);
            check(idx, "shannon_optimized");
            row[idx] = value.get<double>();
        }
        d.shannon.push_back(std::move(row));
    }
    for (const auto& constraint : stats) {
        std::unordered_map<int, double> row;
        for (const auto& [key, value] : constraint.at("variables").items()) {
            int idx = std::stoi(key);
            check(idx, "query_stats_ineq");
            row[idx] = value.get<double>();
        }
        row[-1] = constraint.at("rhs").get<double>();  // Store RHS with key -1
        d.stat.push_back(std::move(row));
    }
    return d;
}

// Query ids q for which <dir>/<prefix><q><suffix> exists, ascending.
std::vector<int> discover_ids(const fs::path& dir, const std::string& prefix, const std::string& suffix) {
    std::vector<int> ids;
    std::regex re("^" + prefix + "([0-9]+)" + std::regex_replace(suffix, std::regex(R"(\.)"), R"(\.)") + "$");
    std::error_code ec;
    for (const auto& e : fs::directory_iterator(dir, ec)) {
        std::smatch m;
        std::string name = e.path().filename().string();
        if (std::regex_match(name, m, re)) ids.push_back(std::stoi(m[1]));
    }
    std::sort(ids.begin(), ids.end());
    return ids;
}

std::set<int> parse_id_list(const std::string& s) {
    std::set<int> out;
    std::stringstream ss(s);
    std::string tok;
    while (std::getline(ss, tok, ','))
        if (!tok.empty()) out.insert(std::stoi(tok));
    return out;
}

void print_help(const char* argv0) {
    std::cout <<
        "Usage: " << argv0 << " [MODE] --input-dir DIR [OPTIONS]\n"
        "\n"
        "Times HiGHS LP build+solve over pre-exported LPs (format: docs/LP_JSON_FORMAT.md).\n"
        "\n"
        "Modes:\n"
        "  --parallel, -p       all subqueries of a query in parallel (OpenMP, OMP_NUM_THREADS);\n"
        "                       CSV: query_id,run_id,total_time_ns\n"
        "  --sequential, -s     (default) subqueries one by one;\n"
        "                       CSV: query_id,run_id,lattice,build_ns,solve_ns,estimate\n"
        "  --full-queries, -f   one LP per query (files <kind>_<q>.json, no _subq_);\n"
        "                       CSV: query_id,run_id,build_ns,solve_ns,estimate\n"
        "\n"
        "Options:\n"
        "  --input-dir DIR      input root (default ./input_data). LP files are read from\n"
        "                       DIR/<benchmark>/ if --benchmark is given; otherwise from DIR itself\n"
        "                       if it holds lattice_points_<q>.txt (or <kind>_<q>.json for\n"
        "                       --full-queries), else from its only sub-directory that does.\n"
        "  --benchmark NAME     benchmark sub-directory of --input-dir (e.g. joblight, stats)\n"
        "  --output-dir DIR     output directory, created if missing (default ./output)\n"
        "  --tag NAME           output file is DIR/lp_<tag>_<parallel|sequential|full_queries>.csv\n"
        "                       (default tag: the benchmark name)\n"
        "  --output-file PATH   write the CSV to PATH instead\n"
        "  --n-queries N        only query ids 1..N\n"
        "  --skip IDS           comma-separated query ids to skip (e.g. 29,31)\n"
        "  --n-runs N           runs per query (default 5); run 0 is a warm-up and not written\n"
        "  --warmup-pass        before timing, solve every LP of every query once (untimed; in\n"
        "                       --parallel mode with the same OpenMP loop). Removes the cold-start\n"
        "                       outliers of the first query(s); off by default = original method.\n"
        "  --help, -h           this help\n"
        "\n"
        "estimate = 2^objective (the LP maximises sum(coef*h) with h in log2 units); 'nan' if\n"
        "HiGHS did not report an optimal solution. Times are steady_clock nanoseconds.\n";
}

int main(int argc, char* argv[]) {
    enum ExecutionMode { SEQUENTIAL, PARALLEL, FULL_QUERIES };
    ExecutionMode exec_mode = SEQUENTIAL;
    std::string input_dir = "./input_data";
    std::string output_dir = "./output";
    std::string benchmark, output_tag, output_file;
    int n_queries = -1;
    int n_runs = 5;
    bool warmup_pass = false;
    std::set<int> skip;

    auto need = [&](int& i, const char* opt) -> std::string {
        if (i + 1 >= argc) fail(std::string(opt) + " requires a value");
        return argv[++i];
    };
    for (int i = 1; i < argc; i++) {
        const char* a = argv[i];
        if (!strcmp(a, "--parallel") || !strcmp(a, "-p")) exec_mode = PARALLEL;
        else if (!strcmp(a, "--sequential") || !strcmp(a, "-s")) exec_mode = SEQUENTIAL;
        else if (!strcmp(a, "--full-queries") || !strcmp(a, "-f")) exec_mode = FULL_QUERIES;
        else if (!strcmp(a, "--input-dir")) input_dir = need(i, a);
        else if (!strcmp(a, "--output-dir")) output_dir = need(i, a);
        else if (!strcmp(a, "--output-file")) output_file = need(i, a);
        else if (!strcmp(a, "--benchmark")) benchmark = need(i, a);
        else if (!strcmp(a, "--tag")) output_tag = need(i, a);
        else if (!strcmp(a, "--n-queries")) n_queries = std::atoi(need(i, a).c_str());
        else if (!strcmp(a, "--n-runs")) n_runs = std::atoi(need(i, a).c_str());
        else if (!strcmp(a, "--skip")) skip = parse_id_list(need(i, a));
        else if (!strcmp(a, "--warmup-pass")) warmup_pass = true;
        else if (!strcmp(a, "--help") || !strcmp(a, "-h")) { print_help(argv[0]); return 0; }
        else fail(std::string("unknown argument ") + a + " (see --help)");
    }
    if (n_runs < 2) fail("--n-runs must be >= 2 (run 0 is a discarded warm-up)");

    // ---- resolve the directory holding the LP files
    const bool full = exec_mode == FULL_QUERIES;
    const std::string id_prefix = full ? "query_vars_" : "lattice_points_";
    const std::string id_suffix = full ? ".json" : ".txt";
    fs::path data_dir;
    if (!benchmark.empty()) {
        data_dir = fs::path(input_dir) / benchmark;
        if (!fs::is_directory(data_dir)) fail("benchmark directory " + data_dir.string() + " does not exist");
    } else if (!discover_ids(input_dir, id_prefix, id_suffix).empty()) {
        data_dir = input_dir;
        benchmark = fs::absolute(data_dir).lexically_normal().filename().string();
        if (benchmark.empty()) benchmark = fs::absolute(data_dir).lexically_normal().parent_path().filename().string();
    } else {
        std::vector<fs::path> cands;
        std::error_code ec;
        for (const auto& e : fs::directory_iterator(input_dir, ec))
            if (e.is_directory() && !discover_ids(e.path(), id_prefix, id_suffix).empty()) cands.push_back(e.path());
        if (ec) fail("cannot read --input-dir " + input_dir);
        if (cands.size() != 1)
            fail("cannot infer the benchmark directory under " + input_dir + " (" + std::to_string(cands.size()) +
                 " candidates); pass --benchmark NAME");
        data_dir = cands[0];
        benchmark = data_dir.filename().string();
    }

    std::vector<int> query_ids;
    for (int q : discover_ids(data_dir, id_prefix, id_suffix))
        if ((n_queries <= 0 || q <= n_queries) && !skip.count(q)) query_ids.push_back(q);
    if (query_ids.empty()) fail("no queries found in " + data_dir.string());

    const std::string mode_str = exec_mode == PARALLEL ? "parallel" : full ? "full_queries" : "sequential";
    if (output_file.empty()) {
        std::string tag = output_tag.empty() ? benchmark : output_tag;
        output_file = (fs::path(output_dir) / ("lp_" + tag + "_" + mode_str + ".csv")).string();
    }
    if (fs::path(output_file).has_parent_path()) fs::create_directories(fs::path(output_file).parent_path());

    std::cout << "mode=" << mode_str << " benchmark=" << benchmark << " data_dir=" << data_dir.string()
              << " queries=" << query_ids.size() << " n_runs=" << n_runs
              << " omp_threads=" << omp_get_max_threads() << " warmup_pass=" << warmup_pass
              << " highs=" << highsVersion() << std::endl;

    // ---- load all LPs (outside of any timer)
    std::map<int, std::vector<LpData>> lps;  // query id -> subquery LPs
    size_t n_lps = 0;
    auto t_load = std::chrono::steady_clock::now();
    for (int q : query_ids) {
        const std::string qs = std::to_string(q);
        if (full) {
            lps[q].push_back(load_lp(data_dir, qs));
        } else {
            std::ifstream f(data_dir / ("lattice_points_" + qs + ".txt"));
            int n_lattice = -1;
            if (!(f >> n_lattice) || n_lattice < 0) fail("bad lattice_points_" + qs + ".txt in " + data_dir.string());
            lps[q].reserve(n_lattice);
            for (int l = 0; l < n_lattice; ++l) lps[q].push_back(load_lp(data_dir, qs + "_subq_" + std::to_string(l)));
        }
        n_lps += lps[q].size();
    }
    double load_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_load).count();
    std::cout << "loaded " << n_lps << " LPs in " << std::fixed << std::setprecision(2) << load_s << " s" << std::endl;

    // rows are buffered in memory and written after the timing loops: a file write between two timed runs (slow
    // on a network filesystem) would let the idle OpenMP workers fall asleep and add their wake-up to the next run
    std::ofstream out_file(output_file);
    if (!out_file.is_open()) fail("cannot write " + output_file);
    std::ostringstream out;
    out << std::setprecision(17);
    if (exec_mode == PARALLEL) out << "query_id,run_id,total_time_ns\n";
    else if (full) out << "query_id,run_id,build_ns,solve_ns,estimate\n";
    else out << "query_id,run_id,lattice,build_ns,solve_ns,estimate\n";

    auto estimate_of = [](const SolveResult& r) { return r.optimal ? std::exp2(r.objective) : std::nan(""); };
    size_t n_not_optimal = 0;
    std::vector<std::pair<int, double>> per_query_ms;  // (query, median over timed runs of the per-run total)

    // Pre-initialize thread-local resources of the main thread outside timing loops
    // (OpenMP workers initialise lazily inside run 0, which is discarded).
    initialize_thread_local_resources();

    if (warmup_pass) {
        for (int q : query_ids) {
            const auto& sub = lps[q];
            const int n_sub = sub.size();
            if (exec_mode == PARALLEL) {
                #pragma omp parallel for
                for (int l = 0; l < n_sub; l++) naive_build_and_solve(sub[l]);
            } else {
                for (int l = 0; l < n_sub; l++) naive_build_and_solve(sub[l]);
            }
        }
    }

    for (int q : query_ids) {
        const auto& sub = lps[q];
        const int n_sub = sub.size();
        std::vector<double> run_totals;
        for (int j = 0; j < n_runs; j++) {
            if (exec_mode == PARALLEL) {
                std::vector<SolveResult> res(n_sub);
                std::chrono::steady_clock::time_point begin_total = std::chrono::steady_clock::now();
                #pragma omp parallel for
                for (int l = 0; l < n_sub; l++) {
                    res[l] = naive_build_and_solve(sub[l]);
                }
                std::chrono::steady_clock::time_point end_total = std::chrono::steady_clock::now();
                int64_t total_time = std::chrono::duration_cast<std::chrono::nanoseconds>(end_total - begin_total).count();
                if (j != 0) {
                    out << q << "," << j << "," << total_time << "\n";
                    run_totals.push_back(total_time / 1e6);
                    for (const auto& r : res) n_not_optimal += !r.optimal;
                }
            } else {
                int64_t run_total = 0;
                for (int l = 0; l < n_sub; l++) {
                    SolveResult r = naive_build_and_solve(sub[l]);
                    if (j != 0) {
                        if (full) out << q << "," << j << "," << r.build_ns << "," << r.solve_ns << "," << estimate_of(r) << "\n";
                        else out << q << "," << j << "," << l << "," << r.build_ns << "," << r.solve_ns << "," << estimate_of(r) << "\n";
                        n_not_optimal += !r.optimal;
                        if (!r.optimal && j == 1)
                            std::cerr << "warning: query " << q << (full ? "" : " subquery " + std::to_string(l))
                                      << ": HiGHS status '" << tl_highs->modelStatusToString(tl_highs->getModelStatus())
                                      << "', estimate written as nan" << std::endl;
                    }
                    run_total += r.build_ns + r.solve_ns;
                }
                if (j != 0) run_totals.push_back(run_total / 1e6);
            }
        }
        std::sort(run_totals.begin(), run_totals.end());
        per_query_ms.push_back({q, run_totals[run_totals.size() / 2]});
    }
    out_file << out.str();
    out_file.close();

    // ---- short summary on stdout
    double mean_ms = 0.0;
    for (const auto& [q, ms] : per_query_ms) mean_ms += ms;
    mean_ms /= per_query_ms.size();
    std::cout << std::setprecision(3);
    std::cout << "per-query median over timed runs of the "
              << (exec_mode == PARALLEL ? "parallel wall-clock total" : "sum of build+solve over its LPs") << " [ms]:";
    for (size_t i = 0; i < per_query_ms.size(); ++i)
        std::cout << (i % 8 == 0 ? "\n  " : "  ") << "q" << per_query_ms[i].first << "=" << per_query_ms[i].second;
    std::cout << "\nmean over " << per_query_ms.size() << " queries: " << mean_ms << " ms" << std::endl;
    if (n_not_optimal) std::cerr << "warning: " << n_not_optimal << " timed solves were not optimal" << std::endl;
    std::cout << "wrote " << output_file << std::endl;
    return 0;
}
