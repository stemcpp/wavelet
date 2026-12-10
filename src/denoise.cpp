#include "stem/wavelet.h"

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

Result<Array<f64>> denoise_visushrink(ArrayRef<f64> x, i32 level, const FilterBank& fb,
                                      Allocator* alloc) {
    const usize n = x.size();
    if (n == 0 || fb.lo_d.size() < 2 || fb.hi_d.size() != fb.lo_d.size() || fb.lo_r.size() < 2 ||
        fb.hi_r.size() != fb.lo_r.size()) {
        return ErrorCode::InvalidArgument;
    }
    if (n == 1) {
        Array<f64> copy(alloc);
        copy.push_back(x[0]);
        return copy;
    }

    i32 use_level = level;
    if (use_level <= 0) {
        const i32 max_log = as<i32>(keel::floor(keel::log2(as<f64>(n))));
        use_level = min(max_log, as<i32>(5));
        if (use_level < 1) use_level = 1;
    }

    ArenaTemp scratch = keel::get_scratch(alloc);
    KEEL_TRY_ASSIGN(Wavedec1Result dec, wavedec(x, use_level, fb, scratch.allocator()));
    KEEL_TRY_ASSIGN(Array<f64> cd1,
                    detcoef(dec.c.as_ref(), dec.l.as_ref(), 0, scratch.allocator()));
    KEEL_TRY_ASSIGN(f64 sigma, noise_sigma_mad(cd1.as_ref(), scratch.allocator()));
    const f64 thr = sigma * keel::sqrt(2.0 * keel::log(as<f64>(n)));

    usize off = dec.l[0];
    for (i32 k = 0; k < use_level; ++k) {
        const usize d_len = dec.l[1 + as<usize>(k)];
        for (usize i = 0; i < d_len && off + i < dec.c.size(); ++i) {
            dec.c[off + i] = soft_scalar(dec.c[off + i], thr);
        }
        off += d_len;
    }

    return waverec(dec.c.as_ref(), dec.l.as_ref(), fb, alloc);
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
