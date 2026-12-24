/* Path-tail scores along a curve, on the raw and on the local scale.
 *
 * Raw upper score A_U = sum_i P(I=i) P(J <= p[i+1]); lower A_L uses P(J >= p[i]).
 * Local score H = P(B <= A), where B is the smallest score any curve through
 * the point can give, written in closed form in the counts (D, E) at the cut.
 * For fixed D the qualifying E form a prefix (upper) or suffix (lower) whose
 * boundary moves monotonically with D, so one pointer pass suffices. */
#include <stdlib.h>

static double local_upper(double a, const double *f, const double *F, int lo,
                          int hi, int n, const double *c, int m) {
    double tol = a * (1 + 1e-10) + 1e-15, fn = f[n], h0 = c[0], total = 0;
    int e = -1, first = 1;
    for (int d = lo; d <= hi; d++) {
        double below = d ? F[d - 1] : 0.0, room = F[n - 1] - below;
        if (d == n) {
            if (F[n - 1] * h0 + fn <= tol) total += fn;
            break;
        }
        double cap = room > 0 ? (tol - fn - below * h0) / room : 2.0;
        if (first) {
            int l = -1, r = m + 1;
            while (r - l > 1) { int k = (l + r) / 2; if (c[k] <= cap) l = k; else r = k; }
            e = l; first = 0;
        } else while (e < m && c[e + 1] <= cap) e++;
        if (e >= 0) total += f[d] * c[e];
    }
    return total;
}

static double local_lower(double a, const double *f, const double *F, int lo,
                          int hi, int n, const double *s, int m) {
    double tol = a * (1 + 1e-10) + 1e-15, f0 = f[0], hm = s[m], total = 0;
    int e = 0, first = 1;
    (void)n;
    for (int d = lo; d <= hi; d++) {
        if (d == 0) { if (f0 + (1 - f0) * hm <= tol) total += f0; continue; }
        double room = F[d] - f0, cap = room > 0 ? (tol - f0 - (1 - F[d]) * hm) / room : 2.0;
        if (first) {
            int l = -1, r = m + 1;
            while (r - l > 1) { int k = (l + r) / 2; if (s[k] <= cap) r = k; else l = k; }
            e = r; first = 0;
        } else while (e <= m && s[e] > cap) e++;
        if (e <= m) total += f[d] * s[e];
    }
    return total;
}

void path_scores(int reps, int points, int n, int m, const int *path,
                 const double *pmf, const double *cdf, const int *lo,
                 const int *hi, const double *below, const double *above,
                 int local, double *raw, double *loc) {
#pragma omp parallel for schedule(dynamic, 8)
    for (int q = 0; q < reps; q++) {
        const int *p = path + (long)q * (n + 2);
        double best = 9, bestl = 9;
        for (int k = 0; k < points; k++) {
            const double *f = pmf + (long)k * (n + 1), *F = cdf + (long)k * (n + 1);
            const double *c = below + (long)k * (m + 1), *s = above + (long)k * (m + 1);
            double u = 0, l = 0;
            for (int i = lo[k]; i <= hi[k]; i++) { u += f[i] * c[p[i + 1]]; l += f[i] * s[p[i]]; }
            if (u < best) best = u;
            if (l < best) best = l;
            if (local) {
                /* H <= g(A) and H >= A, so a point with A >= bestl cannot win. */
                if (u < bestl) { double h = local_upper(u, f, F, lo[k], hi[k], n, c, m); if (h < bestl) bestl = h; }
                if (l < bestl) { double h = local_lower(l, f, F, lo[k], hi[k], n, s, m); if (h < bestl) bestl = h; }
            }
        }
        raw[q] = best; loc[q] = bestl;
    }
}

/* Outer hull of the accepted TPR values at each native FPR column.
 * A value is accepted when both scores reach the level. H <= g(A) holds, so
 * the scan starts from the raw cutoff "floor" with g(floor) = level. */
void band_edges(int reps, int points, int n, int m, int size, const int *path,
                const double *pmf, const double *cdf, const int *lo, const int *hi,
                const double *below, const double *above, int local, double level,
                double floor, int *lower, int *upper) {
#pragma omp parallel for schedule(dynamic, 2)
    for (int q = 0; q < reps; q++) {
        const int *p = path + (long)q * (n + 2);
        for (int k = 0; k < points; k++) {
            const double *f = pmf + (long)k * (n + 1), *F = cdf + (long)k * (n + 1);
            double cut = local ? floor : level;
            int a = -1, b = size;
            while (b - a > 1) {
                int j = (a + b) / 2; const double *c = below + (long)j * (m + 1); double u = 0;
                for (int i = lo[k]; i <= hi[k]; i++) u += f[i] * c[p[i + 1]];
                if (u >= cut) a = j; else b = j;
            }
            for (; local && a > 0; a--) {
                const double *c = below + (long)a * (m + 1); double u = 0;
                for (int i = lo[k]; i <= hi[k]; i++) u += f[i] * c[p[i + 1]];
                if (local_upper(u, f, F, lo[k], hi[k], n, c, m) >= level) break;
            }
            upper[(long)q * points + k] = a + 1 < size ? a + 1 : size - 1;
            a = -1; b = size;
            while (b - a > 1) {
                int j = (a + b) / 2; const double *s = above + (long)j * (m + 1); double l = 0;
                for (int i = lo[k]; i <= hi[k]; i++) l += f[i] * s[p[i]];
                if (l >= cut) b = j; else a = j;
            }
            for (; local && b < size - 1; b++) {
                const double *s = above + (long)b * (m + 1); double l = 0;
                for (int i = lo[k]; i <= hi[k]; i++) l += f[i] * s[p[i]];
                if (local_lower(l, f, F, lo[k], hi[k], n, s, m) >= level) break;
            }
            lower[(long)q * points + k] = b > 0 ? b - 1 : 0;
        }
    }
}
