#include "parser.h"
#include "simulation.h"
#include "optimal_reset.h"
#include "time.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <getopt.h>
#include <omp.h>

static void print_usage(const char *prog) {
    fprintf(stderr, "\n"
        "Usage: %s <splits.lss> [target_time] [options]\n"
        "\n"
        "This program creates balanced LiveSplit comparisons with customizable\n"
        "parameters such as goal time and recency weighing. Outputs split times\n"
        "in text that can be copy-pasted into a custom LiveSplit comparison.\n"
        "\n"
        "Target time should be given as hh:mm:ss, mm:ss, or ss (fractional allowed).\n"
        "Required for all modes except --findgoal, where it is optional and used as\n"
        "the upper bound of the search (defaults to the slowest possible run).\n"
        "\n"
        "Examples:\n"
        "  %s splits.lss 0:12:34\n"
        "  %s splits.lss 0:12:34 --linear\n"
        "  %s splits.lss 0:12:34 -w 0.9 --reset\n"
        "  %s splits.lss 0:12:34 --sim 2 1:30.5\n"
        "\n"
        "Options:\n"
        "  -w, --weight <value>\n"
        "      Recency weighing with geometric decay. Default: 0.75 (LiveSplit default).\n"
        "      Recommended for small amounts of data (after a new route discovery).\n"
        "\n"
        "  --linear\n"
        "      Recency weighing with linear decay. Most recent = 1.0, oldest = 0.0.\n"
        "      Recommended long-term when most data is from your current route.\n"
        "\n"         "  --gametime\n"
         "      Use GameTime instead of RealTime from the splits file.\n"
         "      Useful for games with loadless timing (e.g. in-game timers).\n"
         "\n"        "  --sim [start_split] [start_time]\n"
        "      Simulate runs using existing split data and print success odds.\n"
        "      Optionally start from a given split number and accumulated time.\n"
        "\n"
        "  --reset [iterations]\n"
        "      Create a reset comparison: find times where it's equally likely to\n"
        "      hit the goal from the current split as from a fresh reset.\n"
        "      Accounts for IRL time investment. Default iterations: 1.\n"
        "\n"
         "  --findgoal <percentage>\n"
         "      Find the goal time that would give the specified success percentage,\n"
         "      then output the corresponding split times.\n"
         "\n"
         "  --out <file>\n"
         "      Write --findgoal result to the specified file.\n"
         "\n"
         "  --reset-optimal\n"
         "      Compute optimal reset thresholds via value iteration: for each split,\n"
         "      binary-search the time where continuing vs resetting gives equal PB odds.\n"
         "      Minimizes expected time to PB (V(0,0) = E[cycle] / P(PB per cycle)).\n"
         "\n"
         "  --optimal-bins <n>\n"
         "      Number of discretization bins per segment distribution for --reset-optimal.\n"
         "      More bins = finer resolution but slower. Default: 100.\n"
         "\n"
         "  --optimal-iter <n>\n"
         "      Maximum value-iteration rounds for --reset-optimal. Each round recomputes\n"
         "      all thresholds then evaluates the policy. Stops early on convergence.\n"
         "      Default: 50.\n"
         "\n"
          "  --optimal-tol <value>\n"
          "      Relative-change convergence tolerance for --reset-optimal.\n"
          "      Default: 0.001.\n"
         "\n"
          "  --sim-splits [num_sims] [num_closest]\n"
          "      Generate goal splits via Monte Carlo simulation + conditional averaging.\n"
          "      Runs N full simulations, picks the K runs closest to the goal time,\n"
          "      then averages the per-segment times of those K runs. This produces\n"
          "      more realistic splits than the default single-percentile approach.\n"        "      Can be combined with --findgoal to average the runs closest to the\n"
        "      simulated goal time instead of using a single percentile.\n"          "      Default: 500000 simulations, 10000 closest runs.\n"
         "\n"
         "  -t, --threads <count>\n"
        "      Number of threads for parallel simulation. Default: all available.\n"
        "\n"
        "  --help\n"
        "      Show this help message.\n"
        "\n",
        prog, prog, prog, prog, prog);
}

int main(int argc, char *argv[]) {
    if (argc < 2) {
        print_usage(argv[0]);
        return 1;
    }

    // Parse positional arguments and optional flags in a single pass
    const char *file_path = NULL;
    const char *goal_str = NULL;
    WeightMode weight_mode = WEIGHT_GEOMETRIC;
    double weight_mul = 0.75;
    TimeSource time_source = TIME_REALTIME;
    int mode_sim = 0;
    int mode_reset = 0;
    int mode_reset_optimal = 0;
    int mode_findgoal = 0;
    int mode_sim_splits = 0;
    long long sim_splits_n = 500000;
    int sim_splits_k = 10000;
    int reset_optimal_bins = 100;
    int reset_optimal_max_iter = 50;
    double reset_optimal_tol = 0.001;
    int sim_start_split = 0;
    Duration sim_start_time = duration_zero();
    double reset_iterations = 1.0;
    double findgoal_pct = -1.0;
    const char *out_file = NULL;

    for (int i = 1; i < argc; i++) {
        const char *arg = argv[i];

        if (strcmp(arg, "-w") == 0 || strcmp(arg, "--weight") == 0) {
            if (i + 1 < argc) {
                weight_mul = atof(argv[++i]);
            }
        } else if (strcmp(arg, "--linear") == 0) {
            weight_mode = WEIGHT_LINEAR;
        } else if (strcmp(arg, "--gametime") == 0) {
            time_source = TIME_GAMETIME;
        } else if (strcmp(arg, "--sim") == 0) {
            mode_sim = 1;
            if (i + 1 < argc && argv[i + 1][0] != '-') {
                sim_start_split = atoi(argv[++i]);
                if (i + 1 < argc && argv[i + 1][0] != '-') {
                    duration_parse(argv[++i], &sim_start_time);
                }
            }
        } else if (strcmp(arg, "--reset") == 0) {
            mode_reset = 1;
            if (i + 1 < argc && argv[i + 1][0] != '-') {
                reset_iterations = atof(argv[++i]);
            }
        } else if (strcmp(arg, "--reset-optimal") == 0) {
            mode_reset_optimal = 1;
        } else if (strcmp(arg, "--findgoal") == 0) {
            mode_findgoal = 1;
            if (i + 1 < argc && argv[i + 1][0] != '-') {
                findgoal_pct = atof(argv[++i]);
            }
        } else if (strcmp(arg, "--out") == 0) {
            if (i + 1 < argc) {
                out_file = argv[++i];
            }
        } else if (strcmp(arg, "--optimal-bins") == 0) {
            if (i + 1 < argc) {
                reset_optimal_bins = atoi(argv[++i]);
            }
        } else if (strcmp(arg, "--optimal-iter") == 0) {
            if (i + 1 < argc) {
                reset_optimal_max_iter = atoi(argv[++i]);
            }
        } else if (strcmp(arg, "--optimal-tol") == 0) {
            if (i + 1 < argc) {
                reset_optimal_tol = atof(argv[++i]);
            }
        } else if (strcmp(arg, "--sim-splits") == 0) {
            mode_sim_splits = 1;
            if (i + 1 < argc && argv[i + 1][0] != '-') {
                sim_splits_n = atoll(argv[++i]);
                if (i + 1 < argc && argv[i + 1][0] != '-') {
                    sim_splits_k = atoi(argv[++i]);
                }
            }
        } else if (strcmp(arg, "-t") == 0 || strcmp(arg, "--threads") == 0) {
            if (i + 1 < argc) {
                omp_set_num_threads(atoi(argv[++i]));
            }
        } else if (strcmp(arg, "--help") == 0 || strcmp(arg, "-h") == 0) {
            print_usage(argv[0]);
            return 0;
        } else if (arg[0] == '-' && arg[1] != '\0') {
            fprintf(stderr, "Error: Unknown option '%s'\n", arg);
            print_usage(argv[0]);
            return 1;
        } else if (!file_path) {
            file_path = arg;
        } else if (!goal_str) {
            goal_str = arg;
        } else {
            fprintf(stderr, "Error: Unexpected argument '%s'\n", arg);
            print_usage(argv[0]);
            return 1;
        }
    }

    if (!file_path) {
        fprintf(stderr, "Error: Missing splits file path\n");
        print_usage(argv[0]);
        return 1;
    }
    if (!goal_str && !mode_findgoal) {
        fprintf(stderr, "Error: Missing target time\n");
        print_usage(argv[0]);
        return 1;
    }

    // Parse goal time (optional for --findgoal)
    Duration goal = duration_zero();
    bool have_goal = false;
    if (goal_str) {
        if (!duration_parse(goal_str, &goal)) {
            fprintf(stderr, "Error: Invalid goal time format '%s'\n", goal_str);
            return 1;
        }
        have_goal = true;
    }

    // Parse LSS file
    SegmentPDF *segments = NULL;
    int num_segments = parse_lss_file(file_path, &segments, weight_mode, weight_mul,
                                      time_source);
    if (num_segments < 0 || !segments) {
        fprintf(stderr, "Error: Failed to parse '%s'\n", file_path);
        return 1;
    }

    printf("Loaded %d segments from '%s'\n", num_segments, file_path);
    printf("Weight mode: %s (%s)\n",
           weight_mode == WEIGHT_GEOMETRIC ? "geometric" : "linear",
           weight_mode == WEIGHT_GEOMETRIC ? "default -w 0.75" : "linear decay");
    printf("Timing method: %s\n",
           time_source == TIME_GAMETIME ? "GameTime" : "RealTime");

    // For --findgoal without a target time, use the slowest possible run
    // as the upper bound of the binary search.
    if (!have_goal) {
        goal = max_possible_total(segments, num_segments);
        if (goal.seconds <= 0.0) {
            fprintf(stderr, "Error: Could not determine search bound from split data\n");
            free_segments(segments, num_segments);
            return 1;
        }
        char bound_buf[64];
        duration_format(&goal, bound_buf, sizeof(bound_buf));
        printf("No target time given; searching up to slowest possible run (%s)\n",
               bound_buf);
    }

    /* ---------------------------------------------------------------- */
    /*  Execute requested mode                                           */
    /* ---------------------------------------------------------------- */

    if (mode_sim) {
        run_sim(segments, num_segments, sim_start_split, &sim_start_time, &goal);
    } else if (mode_findgoal) {
        if (findgoal_pct <= 0) {
            fprintf(stderr, "Error: --findgoal requires a target percentage\n");
            free_segments(segments, num_segments);
            return 1;
        }
        Duration found_goal = find_goal_by_percentage(segments, num_segments,
                                                       &goal, findgoal_pct);

        if (mode_sim_splits) {
            // Average the simulated runs closest to the found goal instead
            // of using a single percentile for every segment.
            generate_sim_splits(segments, num_segments, &found_goal,
                                sim_splits_n, sim_splits_k);
        } else {
            double pctile = find_percentile_for_goal(segments, num_segments,
                                                     &found_goal);
            if (pctile >= 0.0)
                print_goal_splits(segments, num_segments, pctile, &found_goal);
        }

        if (out_file) {
            FILE *f = fopen(out_file, "w");
            if (f) {
                double total_sec = found_goal.seconds;
                int hours = (int)(total_sec / 3600.0);
                int minutes = (int)((total_sec - hours * 3600.0) / 60.0);
                int secs = (int)(total_sec - hours * 3600.0 - minutes * 60.0);
                char hrs_prefix[16] = {0};
                if (hours > 0) snprintf(hrs_prefix, sizeof(hrs_prefix), "%02d:", hours);
                fprintf(f, "Simulated top %g%% time: %s%d:%02d\n",
                        findgoal_pct, hrs_prefix, minutes, secs);
                fclose(f);
                printf("Result written to '%s'\n", out_file);
            }
        }
    } else if (mode_reset) {
        find_reset_splits(segments, num_segments, &goal, reset_iterations);
    } else if (mode_reset_optimal) {
        OptimalResetResult result = compute_optimal_reset(segments, num_segments,
                                                           &goal,
                                                           reset_optimal_bins,
                                                           reset_optimal_max_iter,
                                                           reset_optimal_tol);
        print_optimal_reset_result(&result, segments, num_segments, &goal);
        free_optimal_reset_result(&result);
    } else if (mode_sim_splits) {
        generate_sim_splits(segments, num_segments, &goal, sim_splits_n, sim_splits_k);
    } else {
        // Default: find_goal_splits
        double pctile = find_percentile_for_goal(segments, num_segments, &goal);
        if (pctile >= 0.0) {
            print_goal_splits(segments, num_segments, pctile, &goal);
        } else {
            fprintf(stderr, "Error: Could not find target percentile. Check goal time.\n");
            free_segments(segments, num_segments);
            return 1;
        }
    }

    free_segments(segments, num_segments);
    return 0;
}