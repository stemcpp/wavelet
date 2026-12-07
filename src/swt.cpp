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

namespace {

[[nodiscard]] f64 clamp_round(f64 v, f64 lo, f64 hi) noexcept {
    const f64 r = keel::round(v);
    if (r < lo) return lo;
    if (r > hi) return hi;
    return r;
}

[[nodiscard]] f64 quantize_iswt(f64 v, IswtQuantize quant) noexcept {
    switch (quant) {
        case IswtQuantize::F64: return v;
        case IswtQuantize::F32: return as<f64>(as<f32>(v));
        case IswtQuantize::I8:  return clamp_round(v, -128.0, 127.0);
        case IswtQuantize::I16: return clamp_round(v, -32768.0, 32767.0);
        case IswtQuantize::I32: return clamp_round(v, -2147483648.0, 2147483647.0);
        case IswtQuantize::I64: return clamp_round(v, -9.2233720368547758e18, 9.2233720368547758e18);
        case IswtQuantize::U8:  return clamp_round(v, 0.0, 255.0);
        case IswtQuantize::U16: return clamp_round(v, 0.0, 65535.0);
        case IswtQuantize::U32: return clamp_round(v, 0.0, 4294967295.0);
        case IswtQuantize::U64: return clamp_round(v, 0.0, 1.8446744073709552e19);
    }
    return v;
}

Result<Array<f64>> iswt_phase_driver(ArrayRef<f64> a_init, MatRef<f64> d_mat, ArrayRef<f64> lo_r,
                                     ArrayRef<f64> hi_r, IswtQuantize quant, Allocator* alloc) {
    const usize lf = lo_r.size();
    if (lf < 2u || (lf & 1u) != 0u || hi_r.size() != lf) {
        return ErrorCode::InvalidArgument;
    }
    const usize n = a_init.size();
    const usize h = d_mat.rows();
    const usize levels = h;
    if (d_mat.cols() != n) {
        return ErrorCode::InvalidData;
    }

    Array<f64> a(alloc);
    a.resize(n);
    for (usize i = 0u; i < n; ++i) {
        a[i] = quantize_iswt(a_init[i], quant);
    }
    if (n == 0u || levels == 0u) {
        return a;
    }

    {
        usize need = 1u;
        for (usize k = 0u; k < levels; ++k) {
            if (need > n / 2u) {
                return ErrorCode::InvalidData;
            }
            need <<= 1u;
        }
    }

    const usize ext = lf / 2u;
    ArenaTemp scratch = keel::get_scratch(alloc);
    const f64* dv = d_mat.data();

    for (usize k = levels; k >= 1u; --k) {
        const usize step = as<usize>(1) << (k - 1u);
        for (usize first = 1u; first <= step; ++first) {
            const usize lon = (n - first) / step + 1u;
            const usize m_e = (lon + 1u) / 2u;
            const usize m_o = lon / 2u;
            if (ext > 2u * m_e || ext > 2u * m_o) {
                return ErrorCode::OutOfRange;
            }
            Array<f64> ae(m_e, 0.0, scratch.allocator());
            Array<f64> de(m_e, 0.0, scratch.allocator());
            Array<f64> ao(m_o, 0.0, scratch.allocator());
            Array<f64> doo(m_o, 0.0, scratch.allocator());
            Array<f64> phase_out(lon, 0.0, scratch.allocator());
            for (usize j = 0u; j < lon; ++j) {
                const usize col = first - 1u + j * step;
                const f64 dval = dv[col * h + (k - 1u)];
                if ((j & 1u) == 0u) {
                    ae[j / 2u] = a[col];
                    de[j / 2u] = dval;
                } else {
                    ao[j / 2u] = a[col];
                    doo[j / 2u] = dval;
                }
            }
            KEEL_TRY(iswt_phase_step(ae.as_ref(), de.as_ref(), ao.as_ref(), doo.as_ref(),
                                     lo_r, hi_r, phase_out.as_mut_ref(), scratch.allocator()));
            for (usize j = 0u; j < lon; ++j) {
                a[first - 1u + j * step] = quantize_iswt(phase_out[j], quant);
            }
        }
    }
    return a;
}

} // namespace

Result<ModwtResult> swt_packed(ArrayRef<f64> x, i32 level, ArrayRef<f64> lo_d, ArrayRef<f64> hi_d,
                               Allocator* alloc) {
    ArenaTemp scratch = keel::get_scratch(alloc);
    KEEL_TRY_ASSIGN(SwtResult ad, swt_ad(x, level, lo_d, hi_d, scratch.allocator()));
    const usize h = ad.levels;
    const usize n = ad.length;
    ModwtResult out(alloc);
    out.levels = h;
    out.length = n;
    out.w.resize((h + 1u) * n);
    for (usize c = 0u; c < n; ++c) {
        for (usize r = 0u; r < h; ++r) {
            out.w[c * (h + 1u) + r] = ad.swd[c * h + r];
        }
        out.w[c * (h + 1u) + h] = ad.swa[c * h + (h - 1u)];
    }
    return out;
}

Result<Array<f64>> iswt_swc(MatRef<f64> swc, ArrayRef<f64> lo_r, ArrayRef<f64> hi_r,
                            IswtQuantize quant, Allocator* alloc) {
    const usize lf = lo_r.size();
    if (lf < 2u || (lf & 1u) != 0u || hi_r.size() != lf || swc.empty()) {
        return ErrorCode::InvalidArgument;
    }
    const usize h = swc.rows();
    const usize n = swc.cols();
    if (h < 2u) {
        Array<f64> out(alloc);
        out.resize(n);
        for (usize i = 0u; i < n; ++i) {
            out[i] = quantize_iswt(swc.data()[i * h], quant);
        }
        return out;
    }
    const usize levels = h - 1u;
    ArenaTemp scratch = keel::get_scratch(alloc);
    Array<f64> a_init(n, 0.0, scratch.allocator());
    const f64* sp = swc.data();
    for (usize c = 0u; c < n; ++c) {
        a_init[c] = sp[c * h + levels];
    }
    Array<f64> d_only(levels * n, 0.0, scratch.allocator());
    for (usize c = 0u; c < n; ++c) {
        for (usize r = 0u; r < levels; ++r) {
            d_only[c * levels + r] = sp[c * h + r];
        }
    }
    return iswt_phase_driver(a_init.as_ref(), MatRef<f64>(d_only.as_ref(), levels, n),
                             lo_r, hi_r, quant, alloc);
}

Result<Array<f64>> iswt_ad(MatRef<f64> swa, MatRef<f64> swd, ArrayRef<f64> lo_r, ArrayRef<f64> hi_r,
                           IswtQuantize quant, Allocator* alloc) {
    const usize lf = lo_r.size();
    if (lf < 2u || (lf & 1u) != 0u || hi_r.size() != lf || swa.empty()) {
        return ErrorCode::InvalidArgument;
    }
    if (swa.cols() != swd.cols()) {
        return ErrorCode::InvalidData;
    }
    const usize a_h = swa.rows();
    const usize n = swa.cols();
    ArenaTemp scratch = keel::get_scratch(alloc);
    Array<f64> a_init(n, 0.0, scratch.allocator());
    const f64* ap = swa.data();
    for (usize c = 0u; c < n; ++c) {
        a_init[c] = ap[c * a_h + (a_h - 1u)];
    }
    return iswt_phase_driver(a_init.as_ref(), swd, lo_r, hi_r, quant, alloc);
}

} // namespace stem::wavelet
