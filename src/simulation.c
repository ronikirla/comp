#include "simulation.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdint.h>
#include <math.h>
#include <omp.h>

/* ------------------------------------------------------------------ */
/*  Fast per-thread RNG (xoshiro128**)                                */
/* ------------------------------------------------------------------ */

typedef struct {
    uint64_t s[2];
} RNG;

static inline uint64_t rng_next(RNG *r) {
    uint64_t s0 = r->s[0];
    uint64_t s1 = r->s[1];

    uint64_t result = (s0 + s1) * 0x2545F4914F6CDD1FULL;
    result = (result ^ (result >> 13)) * 0x2545F4914F6CDD1FULL;
    result = result ^ (result >> 27);

    s0 ^= s1;
    r->s[0] = s1 ^ (s1 << 5) ^ (s1 << 13);
    r->s[1] = s0 + s1;

    return result;
}

static double rng_double(RNG *r) {
    // rng_next returns 64-bit; take top 53 bits, divide by 2^53
    return ((rng_next(r) >> 11) / (double)(1ULL << 53));
}

static RNG rng_seed(uint64_t seed) {
    RNG r;
    // Simple seed splitting
    r.s[0] = seed ^ 0x6A09E667F3BCC908ULL;
    r.s[1] = seed ^ 0xBB67AE8584CAA73BULL;
    for (int i = 0; i < 10; i++) {
        rng_next(&r);
    }
    return r;
}

/* ------------------------------------------------------------------ */
/*  Lookup table precomputation                                        */
/* ------------------------------------------------------------------ */

SegmentLookup *precompute_lookups(const SegmentPDF *segments, int num_segments) {
    SegmentLookup *lookups = calloc(num_segments, sizeof(SegmentLookup));
    if (!lookups) return NULL;

    for (int i = 0; i < num_segments; i++) {
        lookups[i].valid = (segments[i].count > 0);
        if (!lookups[i].valid) continue;
        for (int p = 0; p <= 100; p++) {
            lookups[i].times[p] = pdf_time_at_percentile(&segments[i], p / 100.0);
        }
    }
    return lookups;
}

void free_lookups(SegmentLookup *lookups, int num_segments) {
    (void)num_segments;
    free(lookups);
}

/* ------------------------------------------------------------------ */
/*  finish_at_percentile                                               */
/* ------------------------------------------------------------------ */

Duration finish_at_percentile(const SegmentPDF *segments, int num_segments,
                               double percentile) {
    Duration total = duration_zero();
    for (int i = 0; i < num_segments; i++) {
        Duration t = pdf_time_at_percentile(&segments[i], percentile);
        total.seconds += t.seconds;
    }
    return total;
}

/* ------------------------------------------------------------------ */
/*  find_percentile_for_goal  (iterative bisection)                    */
/* ------------------------------------------------------------------ */

double find_percentile_for_goal(const SegmentPDF *segments, int num_segments,
                                 const Duration *goal) {
    double lo = 0.0, hi = 1.0;
    for (int iter = 0; iter < 100; iter++) {
        double mid = (lo + hi) / 2.0;
        Duration result = finish_at_percentile(segments, num_segments, mid);
        double diff = result.seconds - goal->seconds;
        if (fabs(diff) < 0.1)
            return mid;
        if (diff > 0)
            hi = mid;
        else
            lo = mid;
    }
    return (lo + hi) / 2.0;
}

/* ------------------------------------------------------------------ */
/*  print_goal_splits                                                  */
/* ------------------------------------------------------------------ */

void print_goal_splits(const SegmentPDF *segments, int num_segments,
                       double percentile, const Duration *goal) {
    char buf[64];
    printf("Found percentile: %f\n", percentile);
    Duration accum = duration_zero();
    for (int i = 0; i < num_segments - 1; i++) {
        Duration t = pdf_time_at_percentile(&segments[i], percentile);
        accum.seconds += t.seconds;
        duration_format(&accum, buf, sizeof(buf));
        printf("%s\n", buf);
    }
    duration_format(goal, buf, sizeof(buf));
    printf("%s\n", buf);
}

/* ------------------------------------------------------------------ */
/*  simulate_one  (single Monte Carlo run)                             */
/* ------------------------------------------------------------------ */

static inline int simulate_one(const SegmentLookup *lookups, int num_segments,
                               int start_segment, double start_sec,
                               double goal_sec, const Duration *reset_times,
                               RNG *rng) {
    double sum = start_sec;
    int skip = start_segment;
    int hit_reset = 0;

    double percentile = rng_double(rng);
    int pidx = (int)(percentile * 100.0 + 0.5);
    if (pidx > 100) pidx = 100;
    if (pidx < 0) pidx = 0;

    int reroll = 1;  // chunk_size = 1 (no chunking)

    for (int idx = 0; idx < num_segments; idx++) {
        /* Python: skip decrement is after the if block,
           so skipped segments are completely bypassed */
        if (skip > 0) {
            skip--;
            continue;
        }

        if (!lookups[idx].valid) continue;
        sum += lookups[idx].times[pidx].seconds;

        /* Python: reset check is INSIDE "if skip <= 0:",
           AFTER adding time to sum */
        if (reset_times && idx < num_segments - 1) {
            if (reset_times[idx].seconds > 0 &&
                sum > reset_times[idx].seconds) {
                hit_reset = 1;
                break;
            }
        }

        reroll--;
        if (reroll <= 0) {
            percentile = rng_double(rng);
            pidx = (int)(percentile * 100.0 + 0.5);
            if (pidx > 100) pidx = 100;
            if (pidx < 0) pidx = 0;
            reroll = 1;
        }
    }

    // Python uses "s <= g" (inclusive)
    return (!hit_reset && sum <= goal_sec) ? 1 : 0;
}

/* ------------------------------------------------------------------ */
/*  Fixed-count parallel batch                                         */
/* ------------------------------------------------------------------ */

static long long run_sim_batch(const SegmentLookup *lookups, int num_segments,
                               int start_segment, double start_sec,
                               double goal_sec, const Duration *reset_times,
                               long long n_sims, uint64_t seed) {
    long long success = 0;

#pragma omp parallel reduction(+ : success)
    {
        int tid = omp_get_thread_num();
        RNG rng = rng_seed(seed + (uint64_t)(tid + 1) * 2654435761ULL);

#pragma omp for schedule(static)
        for (long long i = 0; i < n_sims; i++) {
            success += simulate_one(lookups, num_segments, start_segment,
                                    start_sec, goal_sec, reset_times, &rng);
        }
    }

    return success;
}

/* ------------------------------------------------------------------ */
/*  estimate_pct  (adaptive Monte Carlo estimate)                      */
/* ------------------------------------------------------------------ */

typedef struct {
    long long pilot;      // initial batch size
    long long low_min;    // minimum total when estimated pct < 0.05%
    long long max_sims;   // hard cap on total simulations
    double rel_se;        // relative standard-error target (fraction of pct)
    double min_se;        // absolute standard-error floor (percentage points)
    uint64_t seed;
} EstimateParams;

typedef struct {
    double pct;
    long long sims;
} EstimateResult;

/*
 * Estimate the success percentage with a controlled standard error.
 *
 * A pilot batch runs first. If target_pct > 0 and the pilot estimate is
 * clearly outside [0.5 * target, 1.5 * target], the estimate is returned
 * immediately (enough to decide search direction). Otherwise the sample
 * is extended to the number of simulations needed to reach the requested
 * standard error, all in at most two barrier-free parallel loops.
 */
static EstimateResult estimate_pct(const SegmentLookup *lookups,
                                   int num_segments,
                                   int start_segment, double start_sec,
                                   double goal_sec, const Duration *reset_times,
                                   double target_pct,
                                   const EstimateParams *params) {
    long long n = params->pilot;
    long long success = run_sim_batch(lookups, num_segments, start_segment,
                                      start_sec, goal_sec, reset_times,
                                      n, params->seed);

    double pct = 100.0 * success / (double)n;

    if (target_pct > 0 &&
        (pct <= target_pct * 0.5 || pct >= target_pct * 1.5)) {
        EstimateResult r = { pct, n };
        return r;
    }

    long long needed = n;
    if (success == 0) {
        needed = params->low_min;
    } else {
        double p = (double)success / (double)n;
        double target_se = pct * params->rel_se;
        if (target_se < params->min_se) target_se = params->min_se;

        double needed_d = (p * (1.0 - p) * 10000.0) / (target_se * target_se);
        needed = (long long)ceil(needed_d);
        if (needed < n) needed = n;
        if (pct < 0.05 && needed < params->low_min) needed = params->low_min;
    }
    if (needed > params->max_sims) needed = params->max_sims;

    if (needed > n) {
        success += run_sim_batch(lookups, num_segments, start_segment,
                                 start_sec, goal_sec, reset_times,
                                 needed - n,
                                 params->seed * 6364136223846793005ULL + 1);
        n = needed;
        pct = 100.0 * success / (double)n;
    }

    EstimateResult r = { pct, n };
    return r;
}

/* ------------------------------------------------------------------ */
/*  simulate_runs  (parallel Monte Carlo via OpenMP)                   */
/* ------------------------------------------------------------------ */

long long simulate_runs(const SegmentPDF *segments, int num_segments,
                        int start_segment, const Duration *start_time,
                        const Duration *goal, const Duration *reset_times,
                        double target_pct, double *result) {

    SegmentLookup *lookups = precompute_lookups(segments, num_segments);
    if (!lookups) {
        *result = 0.0;
        return 0;
    }

    EstimateParams params;
    params.pilot = 20000;
    params.low_min = (target_pct > 0) ? 100000 : 200000;
    params.max_sims = 2000000;
    params.rel_se = 0.005;
    params.min_se = 0.01;
    params.seed = 0x243F6A8885A308D3ULL;

    EstimateResult est = estimate_pct(lookups, num_segments, start_segment,
                                      start_time->seconds, goal->seconds,
                                      reset_times, target_pct, &params);

    free_lookups(lookups, num_segments);
    *result = est.pct;
    return est.sims;
}

/* ------------------------------------------------------------------ */
/*  repeated_odds  helper                                              */
/* ------------------------------------------------------------------ */

static double repeated_odds(double p0, double n) {
    return (1.0 - pow(1.0 - p0 / 100.0, (int)n)) * 100.0;
}

/* ------------------------------------------------------------------ */
/*  find_reset_splits                                                  */
/* ------------------------------------------------------------------ */

void find_reset_splits(const SegmentPDF *segments, int num_segments,
                       const Duration *goal, double max_iterations) {

    // Python: rt = [None] * len(segments), rt[start_split - 1] = mid
    // start_split = si + 1, so rt[si] = mid
    // Checks reset_times[idx] at idx = si+1 (first processed segment)
    // which is rt[si+1] = None, so we match Python exactly: times[si] = mid
    int num_reset_slots = num_segments;
    Duration *times = calloc(num_reset_slots, sizeof(Duration));
    if (!times) return;

    for (double iter = 0; iter < max_iterations; iter++) {
        Duration *times_prev = calloc(num_reset_slots, sizeof(Duration));
        memcpy(times_prev, times, num_reset_slots * sizeof(Duration));

        double base_pct;
        Duration zero = duration_zero();
        /* On first iteration times_prev is all zeros (like Python None),
           on subsequent iterations it contains the previous iteration's reset times.
           Python: simulate_runs(0, timedelta(seconds=0), goal, times_prev) */
        simulate_runs(segments, num_segments, 0, &zero,
                      goal, times_prev, -1, &base_pct);

        printf("Base percentage: %.4f%%\n", base_pct);

        if (base_pct < 0.1) {
            fprintf(stderr, "Warning: Too low odds, estimates may be wrong\n");
        }

        for (int si = 0; si < num_reset_slots; si++) {
            int start_split = si + 1;
            printf("Split: %d / %d\n", start_split, num_segments);

            Duration lo = duration_zero();
            Duration hi = *goal;

            for (int search_iter = 0; search_iter < 50; search_iter++) {
                Duration sum_lo_hi = duration_add(&lo, &hi);
                Duration mid = duration_div(&sum_lo_hi, 2.0);

                char buf[64];
                duration_format(&mid, buf, sizeof(buf));
                printf("  Time: %s\n", buf);

                if (fabs(lo.seconds - hi.seconds) < 1.0) {
                    times[si] = mid;
                    break;
                }

                // run_progress_factor
                double run_progress_factor = goal->seconds / (goal->seconds - mid.seconds);
                if (run_progress_factor <= 1.0 || run_progress_factor > 100.0) {
                    times[si] = mid;
                    break;
                }

                double target = repeated_odds(base_pct, run_progress_factor);
                double actual;
                const Duration *reset_arr = times_prev;
                simulate_runs(segments, num_segments, start_split, &mid,
                              goal, reset_arr, target, &actual);

                // Python uses adjusted = repeated_odds(actual, run_progress_factor)
                // then compares adjusted to base_pct
                double adjusted = repeated_odds(actual, run_progress_factor);

                if (adjusted <= base_pct * 1.01 && adjusted >= base_pct * 0.99) {
                    times[si] = mid;
                    break;
                } else if (adjusted < base_pct) {
                    hi.seconds = mid.seconds;
                } else {
                    lo.seconds = mid.seconds;
                }
            }
        }

        printf("Iteration: %.0f\n", iter + 1);
        {
        char buf[64];
        for (int i = 0; i < num_segments - 1; i++) {
            duration_format(&times[i], buf, sizeof(buf));
            printf("%s\n", buf);
        }
        duration_format(goal, buf, sizeof(buf));
        printf("%s\n", buf);
        }

        free(times_prev);
    }

    free(times);
}

/* ------------------------------------------------------------------ */
/*  max_possible_total                                                 */
/* ------------------------------------------------------------------ */

Duration max_possible_total(const SegmentPDF *segments, int num_segments) {
    Duration total = duration_zero();
    for (int i = 0; i < num_segments; i++) {
        if (segments[i].count == 0) continue;
        // Samples are sorted by time after pdf_finalize().
        total.seconds += segments[i].samples[segments[i].count - 1].time.seconds;
    }
    return total;
}

/* ------------------------------------------------------------------ */
/*  find_goal_by_percentage                                            */
/* ------------------------------------------------------------------ */

Duration find_goal_by_percentage(const SegmentPDF *segments, int num_segments,
                                  const Duration *search_start, double target_pct) {
    Duration lo = duration_zero();
    Duration hi = *search_start;

    SegmentLookup *lookups = precompute_lookups(segments, num_segments);
    if (!lookups) return *search_start;

    for (int iter = 0; iter < 20; iter++) {
        Duration sum_lo_hi = duration_add(&lo, &hi);
        Duration mid = duration_div(&sum_lo_hi, 2.0);

        EstimateParams params;
        params.pilot = 20000;
        params.low_min = 100000;
        params.max_sims = 2000000;
        params.rel_se = 0.002;  // 0.2% relative standard error
        params.min_se = 0.03;   // percentage points, absolute floor
        params.seed = 0x9E3779B97F4A7C15ULL +
                      (uint64_t)iter * 0x100000001B3ULL;

        EstimateResult est = estimate_pct(lookups, num_segments, 0, 0.0,
                                          mid.seconds, NULL, target_pct, &params);
        double pct = est.pct;

        if (pct < target_pct)
            lo.seconds = mid.seconds;
        else
            hi.seconds = mid.seconds;
    }

    free_lookups(lookups, num_segments);

    // Midpoint of the final bracket (same as the Python implementation)
    Duration sum_final = duration_add(&lo, &hi);
    Duration new_goal = duration_div(&sum_final, 2.0);

    return new_goal;
}

/* ------------------------------------------------------------------ */
/*  run_sim                                                            */
/* ------------------------------------------------------------------ */

void run_sim(const SegmentPDF *segments, int num_segments,
             int start_segment, const Duration *start_time,
             const Duration *goal) {
    double pct;
    simulate_runs(segments, num_segments, start_segment, start_time,
                  goal, NULL, -1, &pct);
    printf("%.2f%%\n", pct);
}

/* ------------------------------------------------------------------ */
/*  generate_sim_splits  (Monte Carlo + conditional averaging)         */
/* ------------------------------------------------------------------ */
/*
 * Instead of picking one percentile for all segments, this runs N full
 * Monte Carlo simulations, selects the K runs whose total time is closest
 * to the goal, then averages the per-segment times of those K runs.
 *
 * Memory-efficient: processes simulations in batches. Only the K closest
 * runs (each with seg_count doubles) are kept in memory at all times.
 */

typedef struct {
    double distance;          /* |total - goal| */
    double seg_times[1];      /* flex array: one double per segment */
} RunEntry;

/* Max-heap over K RunEntry pointers. Root = largest distance. */
typedef struct {
    RunEntry **entries;
    int        size;
    int        capacity;
} ClosestHeap;

static void heap_init(ClosestHeap *h, int capacity) {
    h->entries  = calloc((size_t)capacity, sizeof(RunEntry *));
    h->size     = 0;
    h->capacity = capacity;
}

static void heap_free(ClosestHeap *h) {
    for (int i = 0; i < h->size; i++)
        free(h->entries[i]);
    free(h->entries);
}

static void heap_push(ClosestHeap *h, RunEntry *entry) {
    if (h->size < h->capacity) {
        h->entries[h->size] = entry;
        h->size++;
        int i = h->size - 1;
        while (i > 0) {
            int p = (i - 1) / 2;
            if (h->entries[p]->distance >= entry->distance) break;
            RunEntry *t = h->entries[p]; h->entries[p] = entry; h->entries[i] = t;
            i = p;
        }
    } else if (entry->distance < h->entries[0]->distance) {
        free(h->entries[0]);
        h->entries[0] = entry;
        int i = 0;
        while (1) {
            int best = i, l = 2 * i + 1, r = 2 * i + 2;
            if (l < h->size && h->entries[l]->distance > h->entries[best]->distance) best = l;
            if (r < h->size && h->entries[r]->distance > h->entries[best]->distance) best = r;
            if (best == i) break;
            RunEntry *t = h->entries[best]; h->entries[best] = h->entries[i]; h->entries[i] = t;
            i = best;
        }
    } else {
        free(entry);  /* worse than worst-in-heap, discard */
    }
}

void generate_sim_splits(const SegmentPDF *segments, int num_segments,
                         const Duration *goal, long long num_sims,
                         int num_closest) {

    SegmentLookup *lookups = precompute_lookups(segments, num_segments);
    if (!lookups) return;

    double goal_sec = goal->seconds;
    int seg_count   = num_segments;

    /* Heap holds at most K RunEntry structs.
     * Each entry = sizeof(double) * (1 + seg_count).
     * For K=10000, seg_count=20 → ~1.6 MB. Very cheap. */
    size_t entry_size = sizeof(RunEntry) + (size_t)(seg_count - 1) * sizeof(double);
    ClosestHeap heap;
    heap_init(&heap, num_closest);

    /* Process in batches so memory stays O(K * seg_count).
     * BATCH = 16384 runs per batch → tiny temporary buffer. */
    const long long BATCH = 16384;
    double *batch_total = malloc(BATCH * sizeof(double));
    double *batch_segs  = malloc(BATCH * (size_t)seg_count * sizeof(double));

    if (!batch_total || !batch_segs) {
        fprintf(stderr, "Error: failed to allocate batch buffers\n");
        free(batch_total); free(batch_segs);
        heap_free(&heap);
        free_lookups(lookups, num_segments);
        return;
    }

    printf("Running %lld Monte Carlo simulations (batch=%lld)...\n", num_sims, BATCH);

    long long done = 0;
    int last_pct = -1;
    while (done < num_sims) {
        long long batch_size = num_sims - done;
        if (batch_size > BATCH) batch_size = BATCH;

        /* ---- simulate this batch (parallel) ---- */
#pragma omp parallel
        {
            int tid = omp_get_thread_num();
            RNG rng = rng_seed((uint64_t)(done + tid + 42) * 2654435761ULL);

#pragma omp for nowait
            for (long long b = 0; b < batch_size; b++) {
                double total = 0.0;
                double *seg_ptr = &batch_segs[(size_t)b * (size_t)seg_count];

                for (int seg = 0; seg < seg_count; seg++) {
                    if (!lookups[seg].valid) {
                        seg_ptr[seg] = 0.0;
                        continue;
                    }
                    double pctile = rng_double(&rng);
                    int pidx = (int)(pctile * 100.0 + 0.5);
                    if (pidx > 100) pidx = 100;
                    if (pidx < 0)  pidx = 0;
                    double st = lookups[seg].times[pidx].seconds;
                    seg_ptr[seg] = st;
                    total += st;
                }
                batch_total[b] = total;
            }
        }

        /* ---- merge batch into heap (single-threaded, fast) ---- */
        for (long long b = 0; b < batch_size; b++) {
            double distance = fabs(batch_total[b] - goal_sec);
            RunEntry *entry = malloc(entry_size);
            entry->distance = distance;
            memcpy(entry->seg_times, &batch_segs[(size_t)b * (size_t)seg_count],
                   (size_t)seg_count * sizeof(double));
            heap_push(&heap, entry);
        }

        done += batch_size;

        /* Progress: print every 10% */
        int pct = (int)((double)done * 100 / num_sims);
        if (pct / 10 > last_pct / 10 && pct < 100) {
            last_pct = pct;
            printf("  Progress: %d%%\n", pct);
        }
    }

    free(batch_total);
    free(batch_segs);

    /* ---------------------------------------------------------------- */
    /*  Average per-segment times of the K closest runs                 */
    /* ---------------------------------------------------------------- */

    double *seg_sum = calloc((size_t)seg_count, sizeof(double));
    if (!seg_sum) {
        fprintf(stderr, "Error: failed to allocate segment sum buffer\n");
        heap_free(&heap);
        free_lookups(lookups, num_segments);
        return;
    }

    int k = heap.size;
    for (int h = 0; h < k; h++) {
        for (int seg = 0; seg < seg_count; seg++) {
            seg_sum[seg] += heap.entries[h]->seg_times[seg];
        }
    }

    /* ---------------------------------------------------------------- */
    /*  Print cumulative splits                                         */
    /* ---------------------------------------------------------------- */

    char buf[64];
    double worst_dist = (k > 0) ? heap.entries[0]->distance : 0.0;
    printf("Using %d closest runs (worst distance from goal: %.2fs)\n",
           k, worst_dist);
    printf("Simulated splits (conditional average):\n");

    double accum = 0.0;
    for (int seg = 0; seg < seg_count - 1; seg++) {
        accum += seg_sum[seg] / (double)k;
        Duration d = { .seconds = accum };
        duration_format(&d, buf, sizeof(buf));
        printf("%s\n", buf);
    }
    duration_format(goal, buf, sizeof(buf));
    printf("%s\n", buf);

    free(seg_sum);
    heap_free(&heap);
    free_lookups(lookups, num_segments);
}
