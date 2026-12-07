#include "stem/wavelet.h"

#include "keel/arena.h"

using namespace keel;

namespace stem::wavelet {

namespace {

[[nodiscard]] usize add_mod(usize a, usize b, usize n) noexcept {
    return (a >= n - b) ? (a - (n - b)) : (a + b);
}

[[nodiscard]] usize sub_mod(usize a, usize b, usize n) noexcept {
    return (a >= b) ? (a - b) : (a + (n - b));
}

Array<f64> circ_corr_fwd(ArrayRef<f64> x, ArrayRef<f64> h, usize step_mod, Allocator* alloc) {
    const usize n = x.size();
    Array<f64> y(alloc);
    y.resize(n);
    for (usize i = 0; i < n; ++i) y[i] = 0.0;
    if (n == 0 || h.empty()) return y;
    for (usize i = 0; i < n; ++i) {
        f64 acc = 0.0;
        usize idx = i;
        for (usize j = 0; j < h.size(); ++j) {
            acc += h[j] * x[idx];
            idx = add_mod(idx, step_mod, n);
        }
        y[i] = acc;
    }
    return y;
}

Array<f64> circ_corr_back(ArrayRef<f64> x, ArrayRef<f64> h, usize step_mod, Allocator* alloc) {
    const usize n = x.size();
    Array<f64> y(alloc);
    y.resize(n);
    for (usize i = 0; i < n; ++i) y[i] = 0.0;
    if (n == 0 || h.empty()) return y;
    for (usize i = 0; i < n; ++i) {
        f64 acc = 0.0;
        usize idx = i;
        for (usize j = 0; j < h.size(); ++j) {
            acc += h[j] * x[idx];
            idx = sub_mod(idx, step_mod, n);
        }
        y[i] = acc;
    }
    return y;
}

} // namespace

Result<SwtResult> swt_ad(ArrayRef<f64> x, i32 level, ArrayRef<f64> lo_d, ArrayRef<f64> hi_d,
                         Allocator* alloc) {
    const usize lf = lo_d.size();
    if (level < 1 || lf < 2 || (lf & 1u) != 0u || lf != hi_d.size()) {
        return ErrorCode::InvalidArgument;
    }

    const usize n = x.size();
    const usize h_rows = as<usize>(level);
    if (n == 0 || h_rows >= sizeof(usize) * 8) {
        return ErrorCode::InvalidArgument;
    }

    const usize needed = as<usize>(1) << h_rows;
    if (n % needed != 0) {
        return ErrorCode::InvalidArgument;
    }
    if (h_rows > Limits<usize>::kMax / n) {
        return ErrorCode::Overflow;
    }

    ArenaTemp scratch = keel::get_scratch(alloc);
    Array<f64> xv(scratch.allocator());
    xv.resize(n);
    for (usize i = 0; i < n; ++i) xv[i] = x[i];

    Array<f64> a_row(scratch.allocator());
    Array<f64> d_row(scratch.allocator());
    a_row.resize(n);
    d_row.resize(n);

    SwtResult res(alloc);
    res.levels = h_rows;
    res.length = n;
    res.swa.resize(h_rows * n);
    res.swd.resize(h_rows * n);

    const usize half = lf / 2;

    auto conv_dilated = [&](ArrayRef<f64> src, ArrayRef<f64> h, usize step,
                            MutArrayRef<f64> out) noexcept {
        for (usize m = 0; m < n; ++m) out[m] = 0.0;
        // Initial offset = (half * step) mod n, computed without overflow.
        usize off = 0;
        for (usize r = 0; r < half; ++r) {
            off = add_mod(off, step, n);
        }
        for (usize t = 0; t < lf; ++t) {
            const f64 ht = h[t];
            if (ht != 0.0) {
                usize idx = off;
                for (usize m = 0; m < n; ++m) {
                    out[m] += ht * src[idx];
                    if (++idx == n) idx = 0;
                }
            }
            off = sub_mod(off, step, n);
        }
    };

    for (usize k = 0; k < h_rows; ++k) {
        const usize step = as<usize>(1) << k;
        conv_dilated(xv.as_ref(), hi_d, step, d_row.as_mut_ref());
        conv_dilated(xv.as_ref(), lo_d, step, a_row.as_mut_ref());
        for (usize c = 0; c < n; ++c) {
            res.swa[c * h_rows + k] = a_row[c];
            res.swd[c * h_rows + k] = d_row[c];
        }
        for (usize c = 0; c < n; ++c) xv[c] = a_row[c];
    }
    return res;
}

Result<ModwtResult> modwt(ArrayRef<f64> x, i32 level, const FilterBank& fb, Allocator* alloc) {
    const usize lf = fb.lo_d.size();
    if (level < 1 || x.empty() || lf < 2 || fb.hi_d.size() != lf) {
        return ErrorCode::InvalidArgument;
    }

    const usize n = x.size();
    const usize lv = as<usize>(level);
    if (lv == Limits<usize>::kMax) {
        return ErrorCode::Overflow;
    }
    const usize h_rows = lv + 1;
    if (h_rows > Limits<usize>::kMax / n) {
        return ErrorCode::Overflow;
    }

    ArenaTemp scratch = keel::get_scratch(alloc);
    Array<f64> h_lo(scratch.allocator());
    Array<f64> h_hi(scratch.allocator());
    h_lo.resize(lf);
    h_hi.resize(lf);
    for (usize i = 0; i < lf; ++i) {
        h_lo[i] = fb.lo_d[lf - 1 - i] * kInvSqrt2;
        h_hi[i] = fb.hi_d[lf - 1 - i] * kInvSqrt2;
    }

    Array<f64> a(scratch.allocator());
    a.resize(n);
    for (usize i = 0; i < n; ++i) a[i] = x[i];

    ModwtResult res(alloc);
    res.levels = lv;
    res.length = n;
    res.w.resize(h_rows * n);
    usize step_mod = 1 % n;
    for (usize k = 0; k < lv; ++k) {
        Array<f64> a_next =
            circ_corr_back(a.as_ref(), h_lo.as_ref(), step_mod, scratch.allocator());
        Array<f64> d_next =
            circ_corr_back(a.as_ref(), h_hi.as_ref(), step_mod, scratch.allocator());
        for (usize c = 0; c < n; ++c) res.w[c * h_rows + k] = d_next[c];
        a = move(a_next);
        step_mod = add_mod(step_mod, step_mod, n);
    }
    for (usize c = 0; c < n; ++c) res.w[c * h_rows + lv] = a[c];
    return res;
}

Result<Array<f64>> imodwt(MatRef<f64> w, const FilterBank& fb, Allocator* alloc) {
    const usize lf = fb.lo_d.size();
    if (w.empty() || w.rows() < 2 || lf < 2 || fb.hi_d.size() != lf) {
        return ErrorCode::InvalidArgument;
    }

    const usize h_rows = w.rows();
    const usize levels = h_rows - 1;
    const usize n = w.cols();
    if (h_rows > Limits<usize>::kMax / n) {
        return ErrorCode::Overflow;
    }

    ArenaTemp scratch = keel::get_scratch(alloc);
    Array<f64> h_lo(scratch.allocator());
    Array<f64> h_hi(scratch.allocator());
    h_lo.resize(lf);
    h_hi.resize(lf);
    for (usize i = 0; i < lf; ++i) {
        h_lo[i] = fb.lo_d[lf - 1 - i] * kInvSqrt2;
        h_hi[i] = fb.hi_d[lf - 1 - i] * kInvSqrt2;
    }

    // Precompute step_mod[k] = (2^k) mod n without shift UB or overflow.
    Array<usize> steps(scratch.allocator());
    steps.resize(levels);
    usize cur_step = 1 % n;
    for (usize k = 0; k < levels; ++k) {
        steps[k] = cur_step;
        cur_step = add_mod(cur_step, cur_step, n);
    }

    const f64* w_ptr = w.data();
    Array<f64> a(alloc);
    a.resize(n);
    for (usize c = 0; c < n; ++c) a[c] = w_ptr[c * h_rows + levels];

    Array<f64> d(scratch.allocator());
    d.resize(n);
    for (usize kk = levels; kk > 0; --kk) {
        const usize k = kk - 1;
        const usize step_mod = steps[k];
        for (usize c = 0; c < n; ++c) d[c] = w_ptr[c * h_rows + k];
        Array<f64> lo = circ_corr_fwd(a.as_ref(), h_lo.as_ref(), step_mod, scratch.allocator());
        Array<f64> hi = circ_corr_fwd(d.as_ref(), h_hi.as_ref(), step_mod, scratch.allocator());
        for (usize c = 0; c < n; ++c) a[c] = lo[c] + hi[c];
    }
    return a;
}

Error iswt_phase_step(ArrayRef<f64> ae, ArrayRef<f64> de, ArrayRef<f64> ao, ArrayRef<f64> doo,
                      ArrayRef<f64> lo_r, ArrayRef<f64> hi_r, MutArrayRef<f64> out,
                      Allocator* alloc) {
    const usize lf = lo_r.size();
    if (lf < 2u || (lf & 1u) != 0u || hi_r.size() != lf) {
        return ErrorCode::InvalidArgument;
    }
    if (ae.size() != de.size() || ao.size() != doo.size()) {
        return ErrorCode::InvalidArgument;
    }
    const usize lon = ae.size() + ao.size();
    if (out.size() < lon) {
        return ErrorCode::InvalidArgument;
    }
    if (lon == 0u) return Error::ok();

    const usize ext = lf / 2u;
    ArenaTemp scratch = keel::get_scratch(alloc);

    auto upconvv = [&](ArrayRef<f64> x, ArrayRef<f64> f, Array<f64>& dst) -> Error {
        const usize m = x.size();
        const usize un = 2u * m;
        if (ext > un) return ErrorCode::InvalidArgument;
        const usize en = un + 2u * ext;
        Array<f64> e(en, 0.0, scratch.allocator());
        for (usize i = 0u; i < m; ++i) e[ext + 2u * i] = x[i];
        if (un > 0u) {
            for (usize i = 0u; i < ext; ++i) {
                e[i] = e[ext + ((i + un) - (ext % un)) % un];
                e[ext + un + i] = e[ext + (i % un)];
            }
        }
        Array<f64> c(en + lf - 1u, 0.0, scratch.allocator());
        for (usize i = 0u; i < en; ++i) {
            const f64 v = e[i];
            if (v == 0.0) continue;
            for (usize j = 0u; j < lf; ++j) c[i + j] += v * f[j];
        }
        dst.assign(lon, 0.0);
        for (usize i = 0u; i < lon; ++i) dst[i] = c[lf - 1u + i];
        return Error::ok();
    };

    auto idwt_loc = [&](ArrayRef<f64> xa, ArrayRef<f64> xd, bool shift, Array<f64>& y1) -> Error {
        Array<f64> y2(scratch.allocator());
        KEEL_TRY(upconvv(xa, lo_r, y1));
        KEEL_TRY(upconvv(xd, hi_r, y2));
        if (shift) {
            const f64 last = y1[lon - 1u] + y2[lon - 1u];
            for (usize i = lon; i > 1u; --i) y1[i - 1u] = y1[i - 2u] + y2[i - 2u];
            y1[0] = last;
        } else {
            for (usize i = 0u; i < lon; ++i) y1[i] += y2[i];
        }
        return Error::ok();
    };

    Array<f64> x1(scratch.allocator());
    Array<f64> x2(scratch.allocator());
    KEEL_TRY(idwt_loc(ae, de, false, x1));
    KEEL_TRY(idwt_loc(ao, doo, true, x2));
    for (usize j = 0u; j < lon; ++j) {
        out[j] = 0.5 * (x1[j] + x2[j]);
    }
    return Error::ok();
}

} // namespace stem::wavelet
