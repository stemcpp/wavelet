#include "stem/wavelet.h"

#include "keel/algo.h"
#include "keel/arena.h"

using namespace keel;

namespace stem::wavelet {

namespace {

// In-place heapsort on finite f64 values (zero STL, guaranteed O(n log n)).
void sort_f64(f64* data, usize n) noexcept {
    if (n < 2) return;
    auto sift_down = [data](usize start, usize end) {
        usize root = start;
        while (2 * root + 1 < end) {
            usize child = 2 * root + 1;
            if (child + 1 < end && data[child] < data[child + 1]) ++child;
            if (data[root] < data[child]) {
                swap(data[root], data[child]);
                root = child;
            } else {
                break;
            }
        }
    };
    for (usize i = n / 2; i > 0; --i) sift_down(i - 1, n);
    for (usize end = n - 1; end > 0; --end) {
        swap(data[0], data[end]);
        sift_down(0, end);
    }
}

[[nodiscard]] f64 soft_scalar(f64 x, f64 t) noexcept {
    if (is_nan(x) || is_nan(t)) return kNaN;
    if (x == 0.0) return 0.0;
    const f64 ax = keel::abs(x);
    const f64 mag = ax - t;
    if (mag <= 0.0) return 0.0;
    return keel::signbit(x) ? -mag : mag;
}

constexpr f64 kMadSigma = 0.6744897501960817; // sqrt(2) * erfcinv(0.5)

constexpr f64 kGlNodes[16] = {
    0.048307665687738324, 0.14447196158279649,  0.23928736225213706,  0.33186860228212767,
    0.42135127613063533,  0.50689990893222936,  0.5877157572407623,   0.66304426693021523,
    0.73218211874028971,  0.79448379596794239,  0.84936761373256997,  0.89632115576605209,
    0.93490607593773967,  0.96476225558750639,  0.98561151154526838,  0.99726386184948157,
};

constexpr f64 kGlWeights[16] = {
    0.096540088514727659, 0.095638720079274708, 0.093844399080804511, 0.09117387869576378,
    0.087652093004403783, 0.083311924226946707, 0.078193895787070228, 0.072345794108848338,
    0.065822222776361683, 0.058684093478535565, 0.050998059262376091, 0.042835898022226836,
    0.034273862913021765, 0.025392065309262024, 0.016274394730905743, 0.0070186100094705058,
};

[[nodiscard]] f64 phi_cdf(f64 x) noexcept {
    return 0.5 * keel::erfc(-x * kInvSqrt2);
}

[[nodiscard]] f64 beta_cauchy(f64 ax) noexcept {
    if (ax < 1e-4) {
        const f64 a2 = ax * ax;
        return -0.5 + a2 / 8.0 + (a2 * a2) / 48.0;
    }
    if (ax > 30.0) {
        return 1e100;
    }
    const f64 a2 = ax * ax;
    return (keel::exp(0.5 * a2) - 1.0) / a2 - 1.0;
}

[[nodiscard]] f64 qc_denom(f64 az) noexcept {
    const f64 a2 = az * az;
    return (az > 1e-4) ? (2.0 * (1.0 - keel::exp(-0.5 * a2)) / a2) : (1.0 - 0.25 * a2);
}

[[nodiscard]] f64 qc_prob_gt_nz(f64 az, f64 m) noexcept {
    const f64 a2 = az * az;
    if (az > 9.0) {
        const f64 t0 = (az < 35.0) ? keel::exp(-0.5 * a2) : 0.0;
        const f64 span = 1.0 - t0;
        auto eval_t = [az, a2, m, t0, span](f64 gx, f64 w) noexcept -> f64 {
            const f64 t = t0 + span * gx;
            const f64 v = -2.0 * keel::log(t) / a2;
            const f64 omv = max<f64>(1e-30, 1.0 - v);
            return w * phi_cdf((omv * az - m) / keel::sqrt(omv));
        };
        f64 acc = 0.0;
        for (usize i = 0u; i < 16u; ++i) {
            const f64 node = kGlNodes[i];
            const f64 wt = 0.5 * kGlWeights[i];
            acc += eval_t(0.5 * (1.0 - node), wt) + eval_t(0.5 * (1.0 + node), wt);
        }
        return acc;
    }
    auto eval_pt = [az, a2, m](f64 u, f64 w) noexcept -> f64 {
        const f64 v = 1.0 - u * u;
        const f64 arg = u * az - ((m > 0.0) ? (m / u) : 0.0);
        return w * 2.0 * u * keel::exp(-0.5 * v * a2) * phi_cdf(arg);
    };
    f64 num = 0.0;
    for (usize i = 0u; i < 16u; ++i) {
        const f64 t = kGlNodes[i];
        const f64 wt = 0.5 * kGlWeights[i];
        num += eval_pt(0.5 * (1.0 - t), wt) + eval_pt(0.5 * (1.0 + t), wt);
    }
    return num / qc_denom(az);
}

[[nodiscard]] f64 qc_mean_nz(f64 az) noexcept {
    const f64 a2 = az * az;
    if (az > 9.0) {
        const f64 t0 = (az < 35.0) ? keel::exp(-0.5 * a2) : 0.0;
        const f64 ev = (2.0 / a2) * (1.0 - (1.0 + 0.5 * a2) * t0) / (1.0 - t0);
        return az * (1.0 - ev);
    }
    auto eval_pt = [a2](f64 u, f64 w) noexcept -> f64 {
        const f64 u2 = u * u;
        const f64 v = 1.0 - u2;
        return w * 2.0 * u * u2 * keel::exp(-0.5 * v * a2);
    };
    f64 num = 0.0;
    for (usize i = 0u; i < 16u; ++i) {
        const f64 t = kGlNodes[i];
        const f64 wt = 0.5 * kGlWeights[i];
        num += eval_pt(0.5 * (1.0 - t), wt) + eval_pt(0.5 * (1.0 + t), wt);
    }
    return az * num / qc_denom(az);
}

[[nodiscard]] f64 qc_post_gt(f64 az, f64 m, f64 w_hat, f64 beta_val) noexcept {
    const f64 p_nz = (beta_val > 1e50) ? 1.0 : (w_hat * (1.0 + beta_val) / (1.0 + w_hat * beta_val));
    return p_nz * qc_prob_gt_nz(az, m);
}

[[nodiscard]] f64 solve_qc_w_hat(ArrayRef<f64> z, usize n, Allocator* scratch_alloc) {
    Array<f64> betas(n, scratch_alloc);
    for (usize i = 0u; i < n; ++i) {
        betas[i] = beta_cauchy(keel::abs(z[i]));
    }
    const f64 t_u = keel::sqrt(2.0 * keel::log(as<f64>(n)));
    const f64 p0_u = qc_prob_gt_nz(t_u, 0.0);
    const f64 bt_u = beta_cauchy(t_u);
    const f64 denom_w = (1.0 + bt_u) * p0_u - 0.5 * bt_u;
    const f64 w_lo = (denom_w > 0.0) ? clamp(0.5 / denom_w, 1e-12, 1.0) : 1.0;

    auto score_deriv = [&betas, n](f64 w) noexcept -> f64 {
        f64 s = 0.0;
        for (usize i = 0u; i < n; ++i) {
            const f64 b = betas[i];
            if (b > 1e50) {
                s += 1.0 / w;
            } else {
                s += b / (1.0 + w * b);
            }
        }
        return s;
    };

    if (w_lo >= 1.0 || score_deriv(1.0) >= 0.0) return 1.0;
    if (score_deriv(w_lo) <= 0.0) return w_lo;

    f64 lo = w_lo;
    f64 hi = 1.0;
    for (i32 iter = 0; iter < 60; ++iter) {
        const f64 mid = 0.5 * (lo + hi);
        if (score_deriv(mid) > 0.0) lo = mid;
        else hi = mid;
    }
    return 0.5 * (lo + hi);
}

void denoise_subband_bayes(MutArrayRef<f64> dk, f64 sigma_k, ThresholdRule rule,
                           Allocator* scratch_alloc) {
    const usize n = dk.size();
    Array<f64> z(n, scratch_alloc);
    for (usize i = 0u; i < n; ++i) z[i] = dk[i] / sigma_k;
    const f64 w_hat = solve_qc_w_hat(z.as_ref(), n, scratch_alloc);

    if (rule == ThresholdRule::Soft || rule == ThresholdRule::Hard) {
        f64 lo = 0.0;
        f64 hi = keel::sqrt(2.0 * keel::log(as<f64>(max<usize>(n, 2u)))) + 4.0;
        if (qc_post_gt(0.0, 0.0, w_hat, beta_cauchy(0.0)) >= 0.5) {
            hi = 0.0;
        } else {
            for (i32 iter = 0; iter < 52; ++iter) {
                const f64 mid = 0.5 * (lo + hi);
                if (qc_post_gt(mid, 0.0, w_hat, beta_cauchy(mid)) < 0.5) lo = mid;
                else hi = mid;
            }
        }
        const f64 thr = 0.5 * (lo + hi) * sigma_k;
        if (rule == ThresholdRule::Hard) {
            for (usize i = 0u; i < n; ++i) dk[i] = (keel::abs(dk[i]) > thr) ? dk[i] : 0.0;
        } else {
            for (usize i = 0u; i < n; ++i) dk[i] = soft_scalar(dk[i], thr);
        }
        return;
    }

    for (usize i = 0u; i < n; ++i) {
        const f64 zi = z[i];
        const f64 az = keel::abs(zi);
        const f64 b = beta_cauchy(az);
        const f64 p_nz = (b > 1e50) ? 1.0 : (w_hat * (1.0 + b) / (1.0 + w_hat * b));
        const f64 sgn = (zi >= 0.0) ? 1.0 : -1.0;
        if (rule == ThresholdRule::Mean) {
            dk[i] = sgn * p_nz * qc_mean_nz(az) * sigma_k;
        } else {
            if (p_nz * qc_prob_gt_nz(az, 0.0) <= 0.5) {
                dk[i] = 0.0;
            } else {
                f64 lo = 0.0;
                f64 hi = az;
                for (i32 iter = 0; iter < 52; ++iter) {
                    const f64 mid = 0.5 * (lo + hi);
                    if (p_nz * qc_prob_gt_nz(az, mid) > 0.5) lo = mid;
                    else hi = mid;
                }
                dk[i] = sgn * 0.5 * (lo + hi) * sigma_k;
            }
        }
    }
}

[[nodiscard]] f64 sure_threshold(ArrayRef<f64> dk, f64 sigma_k, Allocator* scratch_alloc) {
    const usize n = dk.size();
    Array<f64> ad(n, scratch_alloc);
    for (usize i = 0u; i < n; ++i) ad[i] = keel::abs(dk[i]);
    sort_f64(ad.data(), n);
    f64 best_risk = Limits<f64>::kMax;
    usize best_idx = 0u;
    f64 cs = 0.0;
    for (usize i = 0u; i < n; ++i) {
        const f64 zi = ad[i] / sigma_k;
        const f64 z2 = zi * zi;
        cs += z2;
        const f64 rem = as<f64>(n - 1u - i);
        const f64 risk = as<f64>(n) - 2.0 * as<f64>(i + 1u) + cs + rem * z2;
        if (risk < best_risk) {
            best_risk = risk;
            best_idx = i;
        }
    }
    return ad[best_idx];
}

void apply_rule_threshold(MutArrayRef<f64> dk, f64 thr, ThresholdRule rule) noexcept {
    const bool is_hard = (rule == ThresholdRule::Hard);
    for (usize i = 0u; i < dk.size(); ++i) {
        const f64 v = dk[i];
        dk[i] = is_hard ? ((keel::abs(v) > thr) ? v : 0.0) : soft_scalar(v, thr);
    }
}

} // namespace

Error threshold_soft(ArrayRef<f64> x, f64 t, MutArrayRef<f64> out) noexcept {
    const usize n = x.size();
    if (out.size() < n) {
        return ErrorCode::InvalidArgument;
    }
    for (usize i = 0; i < n; ++i) {
        out[i] = soft_scalar(x[i], t);
    }
    return Error::ok();
}

Error threshold_hard(ArrayRef<f64> x, f64 t, MutArrayRef<f64> out) noexcept {
    const usize n = x.size();
    if (out.size() < n) {
        return ErrorCode::InvalidArgument;
    }
    if (is_nan(t)) {
        for (usize i = 0; i < n; ++i) out[i] = kNaN;
        return Error::ok();
    }
    for (usize i = 0; i < n; ++i) {
        const f64 xi = x[i];
        if (is_nan(xi)) {
            out[i] = kNaN;
        } else {
            out[i] = (keel::abs(xi) > t) ? xi : 0.0;
        }
    }
    return Error::ok();
}

Error threshold_real(ArrayRef<f64> x, ArrayRef<f64> t, bool hard, MutArrayRef<f64> out) noexcept {
    const usize n = x.size();
    if (out.size() < n || (t.size() != 1u && t.size() != n)) {
        return ErrorCode::InvalidArgument;
    }
    if (n == 0u) return Error::ok();
    if (t.size() == 1u) {
        return hard ? threshold_hard(x, t[0], out) : threshold_soft(x, t[0], out);
    }
    for (usize i = 0u; i < n; ++i) {
        const f64 xi = x[i];
        const f64 ti = t[i];
        if (hard) {
            out[i] = (is_nan(xi) || is_nan(ti)) ? kNaN : ((keel::abs(xi) > ti) ? xi : 0.0);
        } else {
            out[i] = soft_scalar(xi, ti);
        }
    }
    return Error::ok();
}

Error threshold_complex(ArrayRef<c64> x, ArrayRef<f64> t, bool hard, MutArrayRef<c64> out) noexcept {
    const usize n = x.size();
    if (out.size() < n || (t.size() != 1u && t.size() != n)) {
        return ErrorCode::InvalidArgument;
    }
    const bool scalar_t = (t.size() == 1u);
    for (usize i = 0u; i < n; ++i) {
        const c64 z = x[i];
        const f64 ti = scalar_t ? t[0] : t[i];
        const f64 az = keel::hypot(z.real(), z.imag());
        if (hard) {
            out[i] = (az > ti) ? z : c64(0.0, 0.0);
        } else {
            const f64 mag = az - ti;
            out[i] = (mag > 0.0 && az > 0.0) ? (z * (mag / az)) : c64(0.0, 0.0);
        }
    }
    return Error::ok();
}

Result<f64> median_abs(ArrayRef<f64> x, Allocator* alloc) {
    const usize n = x.size();
    if (n == 0u) return 0.0;
    ArenaTemp scratch = keel::get_scratch(alloc);
    Array<f64> tmp(scratch.allocator());
    tmp.resize(n);
    for (usize i = 0u; i < n; ++i) {
        if (is_nan(x[i])) return ErrorCode::InvalidArgument;
        tmp[i] = keel::abs(x[i]);
    }
    sort_f64(tmp.data(), n);
    return ((n & 1u) == 1u) ? tmp[n / 2u] : (0.5 * tmp[n / 2u - 1u] + 0.5 * tmp[n / 2u]);
}

Result<f64> noise_sigma_mad(ArrayRef<f64> detail, Allocator* alloc) {
    const usize n = detail.size();
    if (n == 0) {
        return ErrorCode::InvalidArgument;
    }
    KEEL_TRY_ASSIGN(f64 med, median_abs(detail, alloc));
    return med / 0.6745;
}

Result<Array<f64>> wnoisest_levels(ArrayRef<f64> c, ArrayRef<usize> l, ArrayRef<f64> levels_1based,
                                   Allocator* alloc) {
    if (l.size() < 3u || l.size() > as<usize>(Limits<i32>::kMax)) {
        return ErrorCode::InvalidArgument;
    }
    const i32 n_max = as<i32>(l.size()) - 2;
    const usize k = levels_1based.size();
    Array<f64> out(alloc);
    out.resize(k);
    if (k == 0u) return out;

    ArenaTemp scratch = keel::get_scratch(alloc);
    for (usize i = 0u; i < k; ++i) {
        const f64 lf = levels_1based[i];
        if (!keel::is_finite(lf) || lf < 1.0 || keel::floor(lf) != lf || lf > as<f64>(n_max)) {
            return ErrorCode::InvalidArgument;
        }
        const i32 lev0 = as<i32>(lf) - 1;
        KEEL_TRY_ASSIGN(Array<f64> cd, detcoef(c, l, lev0, scratch.allocator()));
        auto sig = noise_sigma_mad(cd.as_ref(), scratch.allocator());
        out[i] = sig.is_ok() ? sig.value() : 0.0;
    }
    return out;
}

Result<Array<f64>> wnoisest_levels(ArrayRef<f64> c, ArrayRef<usize> l, Allocator* alloc) {
    if (l.size() < 3u || l.size() > as<usize>(Limits<i32>::kMax)) {
        return ErrorCode::InvalidArgument;
    }
    const usize n_max = l.size() - 2u;
    ArenaTemp scratch = keel::get_scratch(alloc);
    Array<f64> levels(n_max, scratch.allocator());
    for (usize i = 0u; i < n_max; ++i) {
        levels[i] = as<f64>(i + 1u);
    }
    return wnoisest_levels(c, l, levels.as_ref(), alloc);
}

Result<Array<f64>> wnoisest_rows(MatRef<f64> x, Allocator* alloc) {
    const usize rows = x.rows();
    const usize cols = x.cols();
    Array<f64> out(alloc);
    out.resize(rows);
    if (rows == 0u) return out;
    if (cols == 0u) {
        for (usize r = 0u; r < rows; ++r) out[r] = 0.0;
        return out;
    }
    ArenaTemp scratch = keel::get_scratch(alloc);
    Array<f64> row_buf(cols, scratch.allocator());
    const f64* ptr = x.data();
    for (usize r = 0u; r < rows; ++r) {
        for (usize c = 0u; c < cols; ++c) row_buf[c] = ptr[c * rows + r];
        KEEL_TRY_ASSIGN(out[r], noise_sigma_mad(row_buf.as_ref(), scratch.allocator()));
    }
    return out;
}

f64 ddencmp_threshold(bool is_denoise, usize n, f64 med_abs_detail) noexcept {
    if (!is_denoise) {
        return med_abs_detail;
    }
    if (n <= 1u) {
        return is_nan(med_abs_detail) ? Limits<f64>::quiet_nan() : 0.0;
    }
    const f64 sigma = med_abs_detail / 0.6745;
    return keel::sqrt(2.0 * keel::log(as<f64>(n))) * sigma;
}

f64 ddencmp_wp_threshold(usize n, f64 med_abs_detail) noexcept {
    if (n <= 1u) {
        return is_nan(med_abs_detail) ? Limits<f64>::quiet_nan() : 0.0;
    }
    keel::unused(med_abs_detail);
    const f64 log2n = keel::log2(as<f64>(n));
    const f64 arg = as<f64>(n) * log2n;
    if (!(arg > 1.0)) return 0.0;
    return keel::sqrt(2.0 * keel::log(arg));
}

Result<f64> ddencmp_2d_med_abs(MatRef<f64> x, const FilterBank& fb, Allocator* alloc) {
    ArenaTemp scratch = keel::get_scratch(alloc);
    KEEL_TRY_ASSIGN(Dwt2Result d, dwt2(x, fb, scratch.allocator()));
    const usize bn = d.ch.size();
    Array<f64> all(3u * bn, scratch.allocator());
    for (usize i = 0u; i < bn; ++i) {
        all[i] = d.ch[i];
        all[bn + i] = d.cv[i];
        all[2u * bn + i] = d.cd[i];
    }
    return median_abs(all.as_ref(), scratch.allocator());
}

Result<Array<f64>> modwt_entropy(ArrayRef<f64> x, i32 level, const FilterBank& fb,
                                 ModwtEntropyKind kind, f64 exponent, bool scaled, bool reflection,
                                 Allocator* alloc) {
    if (x.size() < 2u || fb.lo_d.size() < 2u || fb.hi_d.size() != fb.lo_d.size()) {
        return ErrorCode::InvalidArgument;
    }
    if (kind == ModwtEntropyKind::Renyi && !(exponent >= 0.0)) {
        return ErrorCode::InvalidArgument;
    }
    if (kind == ModwtEntropyKind::Tsallis && !(exponent >= -0.5)) {
        return ErrorCode::InvalidArgument;
    }
    const i32 max_lev = as<i32>(keel::floor(keel::log2(as<f64>(x.size()))));
    const i32 use_lev = (level > 0) ? level : max<i32>(1, max_lev - 1);
    if (use_lev < 1) {
        return ErrorCode::InvalidArgument;
    }

    ArenaTemp scratch = keel::get_scratch(alloc);
    Array<f64> sig_buf(scratch.allocator());
    ArrayRef<f64> sig = x;
    if (reflection) {
        KEEL_TRY_ASSIGN(sig_buf, wextend_1d(x, as<i64>(x.size()), ExtendSide::Right,
                                            ExtendMode::Sym, scratch.allocator()));
        sig = sig_buf.as_ref();
    }
    KEEL_TRY_ASSIGN(ModwtResult mw, modwt(sig, use_lev, fb, scratch.allocator()));

    const usize rows = mw.levels + 1u;
    const usize cols = mw.length;
    const f64* wp = mw.w.data();
    const f64 log_n = keel::log(as<f64>(cols));
    const bool use_shannon = (kind == ModwtEntropyKind::Shannon) ||
                             (keel::abs(exponent - 1.0) < 1e-12);

    Array<f64> out(rows, 0.0, alloc);
    for (usize r = 0u; r < rows; ++r) {
        f64 sum_e = 0.0;
        for (usize c = 0u; c < cols; ++c) {
            const f64 v = wp[c * rows + r];
            if (is_nan(v)) {
                out[r] = kNaN;
                sum_e = -1.0;
                break;
            }
            sum_e += v * v;
        }
        if (sum_e <= 0.0) {
            if (sum_e == 0.0) out[r] = 0.0;
            continue;
        }
        if (use_shannon) {
            f64 h = 0.0;
            for (usize c = 0u; c < cols; ++c) {
                const f64 v = wp[c * rows + r];
                const f64 p = (v * v) / sum_e;
                if (p > 0.0) h -= p * keel::log(p);
            }
            out[r] = (scaled && log_n > 0.0) ? (h / log_n) : h;
        } else if (kind == ModwtEntropyKind::Renyi) {
            f64 sp = 0.0;
            for (usize c = 0u; c < cols; ++c) {
                const f64 v = wp[c * rows + r];
                const f64 p = (v * v) / sum_e;
                if (p > 0.0) sp += keel::pow(p, exponent);
            }
            const f64 h = keel::log(sp) / (1.0 - exponent);
            out[r] = (scaled && log_n > 0.0) ? (h / log_n) : h;
        } else {
            f64 sp = 0.0;
            for (usize c = 0u; c < cols; ++c) {
                const f64 v = wp[c * rows + r];
                const f64 p = (v * v) / sum_e;
                if (p > 0.0) sp += keel::pow(p, exponent);
            }
            if (scaled) {
                const f64 denom = 1.0 - keel::pow(as<f64>(cols), 1.0 - exponent);
                out[r] = (denom != 0.0) ? ((1.0 - sp) / denom) : 0.0;
            } else {
                out[r] = (1.0 - sp) / (exponent - 1.0);
            }
        }
    }
    return out;
}

Result<Array<f64>> denoise_wavelet(ArrayRef<f64> x, const FilterBank& fb,
                                   const DenoiseOptions& opts, Allocator* alloc) {
    const usize n = x.size();
    if (n == 0u || fb.lo_d.size() < 2u || fb.hi_d.size() != fb.lo_d.size() ||
        fb.lo_r.size() < 2u || fb.hi_r.size() != fb.lo_r.size()) {
        return ErrorCode::InvalidArgument;
    }
    if (n == 1u) {
        Array<f64> copy(alloc);
        copy.push_back(x[0]);
        return copy;
    }
    i32 use_level = opts.level;
    if (use_level <= 0) {
        use_level = max<i32>(1, as<i32>(wmaxlev(n, fb.lo_d.size())));
    }

    ThresholdRule rule = opts.rule;
    if (rule == ThresholdRule::Default) {
        rule = (opts.method == DenoiseMethod::Bayes) ? ThresholdRule::Median : ThresholdRule::Soft;
    }

    ArenaTemp scratch = keel::get_scratch(alloc);
    KEEL_TRY_ASSIGN(Wavedec1Result dec, wavedec(x, use_level, fb, scratch.allocator()));
    const usize nc = dec.c.size();
    const usize n_lev = as<usize>(use_level);

    // Offset and length arrays (finest detail k=0 -> dec.l[n_lev], coarsest k=n_lev-1 -> dec.l[1]).
    Array<usize> d_off(n_lev, scratch.allocator());
    Array<usize> d_len(n_lev, scratch.allocator());
    usize cur_off = dec.l[0];
    for (usize r = 0u; r < n_lev; ++r) {
        const usize lev0 = n_lev - 1u - r;
        d_off[lev0] = cur_off;
        d_len[lev0] = dec.l[1u + r];
        cur_off += d_len[lev0];
    }

    KEEL_TRY_ASSIGN(f64 med1,
                    median_abs(ArrayRef<f64>(dec.c.data() + d_off[0], d_len[0]), scratch.allocator()));
    const f64 sigma_ind = med1 / kMadSigma;

    for (usize k = 0u; k < n_lev; ++k) {
        const usize nk = d_len[k];
        if (nk == 0u) continue;
        MutArrayRef<f64> dk(dec.c.data() + d_off[k], nk);

        f64 sigma_k = sigma_ind;
        if (opts.noise == NoiseEstimate::LevelDependent) {
            KEEL_TRY_ASSIGN(f64 mk, median_abs(dk.as_ref(), scratch.allocator()));
            sigma_k = mk / kMadSigma;
        }
        if (!(sigma_k > 0.0)) continue;

        switch (opts.method) {
        case DenoiseMethod::Bayes:
            denoise_subband_bayes(dk, sigma_k, rule, scratch.allocator());
            break;
        case DenoiseMethod::UniversalThreshold:
            apply_rule_threshold(dk, sigma_k * keel::sqrt(2.0 * keel::log(as<f64>(nc))), rule);
            break;
        case DenoiseMethod::Sure:
            apply_rule_threshold(dk, sure_threshold(dk.as_ref(), sigma_k, scratch.allocator()), rule);
            break;
        case DenoiseMethod::Minimax: {
            const f64 thr = (nk > 32u)
                ? (sigma_k * (0.3936 + 0.1829 * keel::log2(as<f64>(nk))))
                : 0.0;
            apply_rule_threshold(dk, thr, rule);
            break;
        }
        case DenoiseMethod::BlockJS: {
            const usize blk = max<usize>(1u, as<usize>(keel::floor(keel::log(as<f64>(nk)))));
            const f64 lambda = 4.50524 * as<f64>(blk) * sigma_k * sigma_k;
            for (usize s = 0u; s < nk; s += blk) {
                const usize end = min<usize>(nk, s + blk);
                f64 s2 = 0.0;
                for (usize j = s; j < end; ++j) s2 += dk[j] * dk[j];
                const f64 scale = (s2 > lambda) ? (1.0 - lambda / s2) : 0.0;
                for (usize j = s; j < end; ++j) dk[j] *= scale;
            }
            break;
        }
        case DenoiseMethod::FDR: {
            Array<f64> ad(nk, scratch.allocator());
            for (usize j = 0u; j < nk; ++j) ad[j] = keel::abs(dk[j]);
            sort_f64(ad.data(), nk);
            const f64 q = 0.05;
            f64 thr = Limits<f64>::kMax;
            for (usize idx = nk; idx > 0u; --idx) {
                const f64 val = ad[idx - 1u];
                const usize rank = nk - idx + 1u;
                const f64 p = keel::erfc((val / sigma_k) * kInvSqrt2);
                if (p <= (as<f64>(rank) / as<f64>(nk)) * q) {
                    thr = val;
                    break;
                }
            }
            apply_rule_threshold(dk, thr, rule);
            break;
        }
        }
    }

    return waverec(dec.c.as_ref(), dec.l.as_ref(), fb, alloc);
}

Result<Mat2DResult<f64>> denoise_wavelet_cols(MatRef<f64> x, const FilterBank& fb,
                                            const DenoiseOptions& opts, Allocator* alloc) {
    const usize rows = x.rows();
    const usize cols = x.cols();
    if (rows == 0u || cols == 0u) {
        return ErrorCode::InvalidArgument;
    }
    Array<f64> out(rows * cols, alloc);
    ArenaTemp scratch = keel::get_scratch(alloc);
    for (usize c = 0u; c < cols; ++c) {
        KEEL_TRY_ASSIGN(Array<f64> col_d,
                        denoise_wavelet(ArrayRef<f64>(x.data() + c * rows, rows), fb, opts,
                                        scratch.allocator()));
        if (col_d.size() != rows) return ErrorCode::InvalidData;
        keel::copy_n(col_d.data(), rows, out.data() + c * rows);
    }
    return Mat2DResult<f64>(move(out), rows, cols);
}

Result<Array<f64>> denoise_visushrink(ArrayRef<f64> x, i32 level, const FilterBank& fb,
                                      Allocator* alloc) {
    DenoiseOptions opts;
    opts.method = DenoiseMethod::UniversalThreshold;
    opts.rule = ThresholdRule::Soft;
    opts.noise = NoiseEstimate::LevelIndependent;
    opts.level = level;
    return denoise_wavelet(x, fb, opts, alloc);
}

f64 entropy(ArrayRef<f64> x, EntropyKind kind, f64 param) noexcept {
    const usize n = x.size();
    f64 e = 0.0;
    switch (kind) {
    case EntropyKind::Shannon:
        for (usize i = 0; i < n; ++i) {
            const f64 xi = x[i];
            if (is_nan(xi)) return kNaN;
            const f64 s2 = xi * xi;
            if (s2 > 0.0) e -= s2 * keel::log(s2);
        }
        break;
    case EntropyKind::LogEnergy:
        for (usize i = 0; i < n; ++i) {
            const f64 xi = x[i];
            if (is_nan(xi)) return kNaN;
            const f64 ax = keel::abs(xi);
            if (ax > 0.0) e += 2.0 * keel::log(ax);
        }
        break;
    case EntropyKind::Threshold:
        if (is_nan(param)) return kNaN;
        for (usize i = 0; i < n; ++i) {
            const f64 xi = x[i];
            if (is_nan(xi)) return kNaN;
            if (keel::abs(xi) > param) e += 1.0;
        }
        break;
    case EntropyKind::Sure: {
        if (is_nan(param)) return kNaN;
        e = as<f64>(n);
        const f64 t2 = param * param;
        for (usize i = 0; i < n; ++i) {
            const f64 xi = x[i];
            if (is_nan(xi)) return kNaN;
            if (keel::abs(xi) <= param) e -= 2.0;
            const f64 s2 = xi * xi;
            e += (s2 < t2) ? s2 : t2;
        }
        break;
    }
    case EntropyKind::Norm:
        if (is_nan(param)) return kNaN;
        for (usize i = 0; i < n; ++i) {
            const f64 xi = x[i];
            if (is_nan(xi)) return kNaN;
            e += keel::pow(keel::abs(xi), param);
        }
        break;
    }
    return e;
}

} // namespace stem::wavelet
