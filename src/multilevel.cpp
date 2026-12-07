#include "stem/wavelet.h"

#include "keel/arena.h"
#include "keel/math.h"

using namespace keel;

namespace stem::wavelet {

namespace {

[[nodiscard]] bool mul_overflow(usize a, usize b, usize& out) noexcept {
    if (a != 0 && b > Limits<usize>::kMax / a) {
        return true;
    }
    out = a * b;
    return false;
}

Array<f64> conv_full_1d(ArrayRef<f64> a, ArrayRef<f64> b, Allocator* alloc) {
    Array<f64> c(alloc);
    if (a.empty() || b.empty()) {
        return c;
    }
    if (a.size() > Limits<usize>::kMax - (b.size() - 1)) {
        return c;
    }
    const usize out_n = a.size() + b.size() - 1;
    c.resize(out_n);
    for (usize i = 0; i < out_n; ++i) {
        c[i] = 0.0;
    }
    for (usize i = 0; i < a.size(); ++i) {
        const f64 ai = a[i];
        for (usize j = 0; j < b.size(); ++j) {
            c[i + j] += ai * b[j];
        }
    }
    return c;
}

} // namespace

Result<f64> wenergy(ArrayRef<f64> c, ArrayRef<usize> l, MutArrayRef<f64> ed_out) noexcept {
    if (l.size() < 3) {
        return ErrorCode::InvalidArgument;
    }
    const usize n_lev = l.size() - 2;
    if (ed_out.size() < n_lev) {
        return ErrorCode::InvalidArgument;
    }

    usize expected_c = l[0];
    if (expected_c > c.size()) {
        return ErrorCode::InvalidArgument;
    }
    for (usize k = 0; k < n_lev; ++k) {
        const usize len = l[1 + k];
        if (len > c.size() - expected_c) {
            return ErrorCode::InvalidArgument;
        }
        expected_c += len;
    }

    // Scale by max |c[i]| to prevent overflow/underflow in sum of squares.
    f64 max_abs = 0.0;
    for (usize i = 0; i < expected_c; ++i) {
        if (keel::is_nan(c[i])) {
            for (usize k = 0; k < n_lev; ++k) ed_out[k] = kNaN;
            return kNaN;
        }
        const f64 a = keel::abs(c[i]);
        if (a > max_abs) max_abs = a;
    }

    if (max_abs == 0.0) {
        for (usize k = 0; k < n_lev; ++k) ed_out[k] = 0.0;
        return 0.0;
    }

    const bool has_inf = keel::is_inf(max_abs);
    const f64 inv_max = has_inf ? 0.0 : (1.0 / max_abs);

    auto band_energy = [&](usize off, usize len) -> f64 {
        f64 s = 0.0;
        if (has_inf) {
            for (usize i = 0; i < len; ++i) {
                if (keel::is_inf(c[off + i])) s += 1.0;
            }
        } else {
            for (usize i = 0; i < len; ++i) {
                const f64 v = c[off + i] * inv_max;
                s += v * v;
            }
        }
        return s;
    };

    const f64 ea_raw = band_energy(0, l[0]);
    f64 total = ea_raw;
    usize off = l[0];
    for (usize k = 0; k < n_lev; ++k) {
        const usize len = l[1 + k];
        const f64 ek = band_energy(off, len);
        ed_out[n_lev - 1 - k] = ek;
        total += ek;
        off += len;
    }

    const f64 scale = (total > 0.0) ? (100.0 / total) : 0.0;
    const f64 ea = ea_raw * scale;
    for (usize k = 0; k < n_lev; ++k) {
        ed_out[k] *= scale;
    }
    return ea;
}

Result<Array<f64>> upcoef(ArrayRef<f64> x, const FilterBank& fb, bool is_detail, i32 level,
                          i64 target_len, Allocator* alloc) {
    if (level < 0 || x.empty() || fb.lo_r.empty() || fb.hi_r.empty() || target_len == 0) {
        return ErrorCode::InvalidArgument;
    }
    Array<f64> y(alloc);
    if (level == 0) {
        y.resize(x.size());
        for (usize i = 0; i < x.size(); ++i) {
            y[i] = x[i];
        }
    } else {
        ArenaTemp scratch = keel::get_scratch(alloc);
        Array<f64> cur(scratch.allocator());
        cur.resize(x.size());
        for (usize i = 0; i < x.size(); ++i) {
            cur[i] = x[i];
        }
        for (i32 i = 0; i < level; ++i) {
            const ArrayRef<f64> filt =
                (i == 0 && is_detail) ? fb.hi_r.as_ref() : fb.lo_r.as_ref();
            if (cur.size() > Limits<usize>::kMax / 2) {
                return ErrorCode::Overflow;
            }
            Array<f64> up(scratch.allocator());
            up.resize(2 * cur.size() - 1);
            for (usize k = 0; k < up.size(); ++k) {
                up[k] = 0.0;
            }
            for (usize k = 0; k < cur.size(); ++k) {
                up[2 * k] = cur[k];
            }
            Allocator* step_alloc = (i + 1 == level && target_len < 0) ? alloc : scratch.allocator();
            cur = conv_full_1d(up.as_ref(), filt, step_alloc);
            if (cur.empty()) {
                return ErrorCode::Overflow;
            }
        }
        if (target_len < 0) {
            return cur;
        }
        if (as<usize>(target_len) < cur.size()) {
            const usize keep = as<usize>(target_len);
            const usize start = (cur.size() - keep) / 2;
            y.resize(keep);
            for (usize i = 0; i < keep; ++i) {
                y[i] = cur[start + i];
            }
            return y;
        }
        y.resize(cur.size());
        for (usize i = 0; i < cur.size(); ++i) {
            y[i] = cur[i];
        }
        return y;
    }

    if (target_len > 0 && as<usize>(target_len) < y.size()) {
        const usize keep = as<usize>(target_len);
        const usize start = (y.size() - keep) / 2;
        Array<f64> cropped(alloc);
        cropped.resize(keep);
        for (usize i = 0; i < keep; ++i) {
            cropped[i] = y[start + i];
        }
        return cropped;
    }
    return y;
}

Result<Array<f64>> wrcoef(ArrayRef<f64> c, ArrayRef<usize> l, ArrayRef<f64> lo_r,
                          ArrayRef<f64> hi_r, bool is_detail, i32 level, Allocator* alloc) {
    if (l.size() < 3 || l.size() > as<usize>(Limits<i32>::kMax) || lo_r.size() < 2 ||
        hi_r.size() != lo_r.size()) {
        return ErrorCode::InvalidArgument;
    }
    const i32 n_max = as<i32>(l.size()) - 2;
    const i32 eff_n = is_detail ? ((level == -1) ? (n_max - 1) : level)
                                : ((level == -1) ? n_max : level);
    if (!is_detail) {
        if (eff_n < 0 || eff_n > n_max) {
            return ErrorCode::InvalidArgument;
        }
    } else {
        if (eff_n < 0 || eff_n >= n_max) {
            return ErrorCode::InvalidArgument;
        }
    }

    usize expected_c = l[0];
    if (expected_c > c.size()) {
        return ErrorCode::InvalidArgument;
    }
    for (i32 k = 0; k < n_max; ++k) {
        const usize step_len = l[1 + as<usize>(k)];
        if (step_len > c.size() - expected_c) {
            return ErrorCode::InvalidArgument;
        }
        expected_c += step_len;
    }

    ArenaTemp scratch = keel::get_scratch(alloc);
    Array<f64> cv(expected_c, scratch.allocator());
    for (usize i = 0; i < expected_c; ++i) {
        cv[i] = c[i];
    }

    Array<usize> d_start(as<usize>(n_max), 0, scratch.allocator());
    Array<usize> d_end(as<usize>(n_max), 0, scratch.allocator());
    {
        usize off = l[0];
        for (i32 idx_l = 1; idx_l <= n_max; ++idx_l) {
            const usize dlen = l[as<usize>(idx_l)];
            const usize lev0 = as<usize>(n_max - idx_l);
            d_start[lev0] = off;
            d_end[lev0] = off + dlen;
            off += dlen;
        }
    }

    if (!is_detail) {
        for (i32 k = 0; k < eff_n; ++k) {
            const usize ku = as<usize>(k);
            for (usize i = d_start[ku]; i < d_end[ku]; ++i) {
                cv[i] = 0.0;
            }
        }
    } else {
        for (usize i = 0; i < l[0]; ++i) {
            cv[i] = 0.0;
        }
        for (i32 k = 0; k < n_max; ++k) {
            if (k == eff_n) {
                continue;
            }
            const usize ku = as<usize>(k);
            for (usize i = d_start[ku]; i < d_end[ku]; ++i) {
                cv[i] = 0.0;
            }
        }
    }

    return appcoef(cv.as_ref(), l, lo_r, hi_r, 0, alloc);
}

usize wmaxlev(usize signal_len, usize filter_len) noexcept {
    if (filter_len < 2 || signal_len < filter_len) {
        return 0;
    }
    usize q = signal_len / (filter_len - 1);
    usize lev = 0;
    while (q > 1) {
        q >>= 1;
        ++lev;
    }
    return lev;
}

Result<Wavedec2Result> wavedec2(MatRef<f64> x, i32 level, const FilterBank& fb, Allocator* alloc) {
    if (level < 1 || x.empty() || fb.lo_d.size() < 2 || fb.hi_d.size() != fb.lo_d.size()) {
        return ErrorCode::InvalidArgument;
    }
    const usize rows = x.rows();
    const usize cols = x.cols();
    usize total_in = 0;
    if (mul_overflow(rows, cols, total_in)) {
        return ErrorCode::Overflow;
    }

    const usize lv = as<usize>(level);
    ArenaTemp scratch = keel::get_scratch(alloc);
    Array<Array<f64>> hs(scratch.allocator());
    Array<Array<f64>> vs(scratch.allocator());
    Array<Array<f64>> ds(scratch.allocator());
    Array<usize> det_r(lv, 0, scratch.allocator());
    Array<usize> det_c(lv, 0, scratch.allocator());
    hs.reserve(lv);
    vs.reserve(lv);
    ds.reserve(lv);

    Array<f64> running(total_in, scratch.allocator());
    const f64* x_ptr = x.data();
    for (usize i = 0; i < total_in; ++i) {
        running[i] = x_ptr[i];
    }
    usize cur_r = rows;
    usize cur_c = cols;

    for (usize k = 0; k < lv; ++k) {
        KEEL_TRY_ASSIGN(Dwt2Result step,
                        dwt2(MatRef<f64>(running.as_ref(), cur_r, cur_c), fb, scratch.allocator()));
        det_r[k] = step.rows;
        det_c[k] = step.cols;
        hs.push_back(move(step.ch));
        vs.push_back(move(step.cv));
        ds.push_back(move(step.cd));
        running = move(step.ca);
        cur_r = step.rows;
        cur_c = step.cols;
    }

    usize total_c = running.size();
    for (usize k = 0; k < lv; ++k) {
        const usize band_sum = hs[k].size();
        if (band_sum > Limits<usize>::kMax / 3 || 3 * band_sum > Limits<usize>::kMax - total_c) {
            return ErrorCode::Overflow;
        }
        total_c += 3 * band_sum;
    }

    Wavedec2Result res(alloc);
    res.c.reserve(total_c);
    for (usize i = 0; i < running.size(); ++i) {
        res.c.push_back(running[i]);
    }
    for (usize k = lv; k > 0; --k) {
        const usize idx = k - 1;
        for (usize i = 0; i < hs[idx].size(); ++i) res.c.push_back(hs[idx][i]);
        for (usize i = 0; i < vs[idx].size(); ++i) res.c.push_back(vs[idx][i]);
        for (usize i = 0; i < ds[idx].size(); ++i) res.c.push_back(ds[idx][i]);
    }

    res.s_rows.reserve(lv + 2);
    res.s_cols.reserve(lv + 2);
    res.s_rows.push_back(cur_r);
    res.s_cols.push_back(cur_c);
    for (usize k = lv; k > 0; --k) {
        res.s_rows.push_back(det_r[k - 1]);
        res.s_cols.push_back(det_c[k - 1]);
    }
    res.s_rows.push_back(rows);
    res.s_cols.push_back(cols);
    return res;
}

Result<Idwt2Result> appcoef2(ArrayRef<f64> c, ArrayRef<usize> s_rows, ArrayRef<usize> s_cols,
                             const FilterBank& fb, i32 level, Allocator* alloc) {
    if (s_rows.size() < 3 || s_cols.size() != s_rows.size() ||
        s_rows.size() > as<usize>(Limits<i32>::kMax)) {
        return ErrorCode::InvalidArgument;
    }
    const i32 n_max = as<i32>(s_rows.size()) - 2;
    const i32 target = (level < 0) ? n_max : level;
    if (target < 0 || target > n_max) {
        return ErrorCode::InvalidArgument;
    }
    if (target < n_max && (fb.lo_r.size() < 2 || fb.hi_r.size() != fb.lo_r.size())) {
        return ErrorCode::InvalidArgument;
    }

    const usize ar = s_rows[0];
    const usize ac = s_cols[0];
    usize an = 0;
    if (ar == 0 || ac == 0 || mul_overflow(ar, ac, an) || an > c.size()) {
        return ErrorCode::InvalidArgument;
    }
    if (target == n_max) {
        Idwt2Result res{Array<f64>(alloc), ar, ac};
        res.out.resize(an);
        for (usize i = 0; i < an; ++i) {
            res.out[i] = c[i];
        }
        return res;
    }

    ArenaTemp scratch = keel::get_scratch(alloc);
    Array<f64> running(an, scratch.allocator());
    for (usize i = 0; i < an; ++i) {
        running[i] = c[i];
    }
    usize cur_r = ar;
    usize cur_c = ac;
    usize off = an;

    for (i32 lev = n_max; lev > target; --lev) {
        const usize s_idx = as<usize>(n_max - lev + 1);
        const usize dr = s_rows[s_idx];
        const usize dc = s_cols[s_idx];
        usize dn = 0;
        usize three_dn = 0;
        if (dr != cur_r || dc != cur_c || mul_overflow(dr, dc, dn) ||
            mul_overflow(as<usize>(3), dn, three_dn) || three_dn > c.size() - off) {
            return ErrorCode::InvalidArgument;
        }
        const MatRef<f64> ca_m(running.as_ref(), cur_r, cur_c);
        const MatRef<f64> ch_m(ArrayRef<f64>(c.data() + off, dn), dr, dc);
        const MatRef<f64> cv_m(ArrayRef<f64>(c.data() + off + dn, dn), dr, dc);
        const MatRef<f64> cd_m(ArrayRef<f64>(c.data() + off + 2 * dn, dn), dr, dc);
        off += three_dn;

        const i32 next_lev = lev - 1;
        const usize tgt_idx =
            (next_lev == 0) ? as<usize>(n_max + 1) : as<usize>(n_max - next_lev + 1);
        const usize tgt_r = s_rows[tgt_idx];
        const usize tgt_c = s_cols[tgt_idx];
        if (tgt_r == 0 || tgt_c == 0 || tgt_r > as<usize>(Limits<i64>::kMax) ||
            tgt_c > as<usize>(Limits<i64>::kMax)) {
            return ErrorCode::InvalidArgument;
        }

        KEEL_TRY_ASSIGN(Idwt2Result step,
                        idwt2(ca_m, ch_m, cv_m, cd_m, fb, as<i64>(tgt_r), as<i64>(tgt_c),
                              (next_lev == target) ? alloc : scratch.allocator()));
        running = move(step.out);
        cur_r = step.rows;
        cur_c = step.cols;
    }

    Idwt2Result res{move(running), cur_r, cur_c};
    return res;
}

Result<Idwt2Result> waverec2(ArrayRef<f64> c, ArrayRef<usize> s_rows, ArrayRef<usize> s_cols,
                             const FilterBank& fb, Allocator* alloc) {
    return appcoef2(c, s_rows, s_cols, fb, 0, alloc);
}

Result<Idwt2Result> detcoef2(ArrayRef<f64> c, ArrayRef<usize> s_rows, ArrayRef<usize> s_cols,
                             Detail2D kind, i32 level, Allocator* alloc) {
    const usize kind_idx = as<usize>(kind);
    if (kind_idx > 2 || s_rows.size() < 3 || s_cols.size() != s_rows.size() ||
        s_rows.size() > as<usize>(Limits<i32>::kMax)) {
        return ErrorCode::InvalidArgument;
    }
    const i32 n_max = as<i32>(s_rows.size()) - 2;
    if (level < 0 || level >= n_max) {
        return ErrorCode::InvalidArgument;
    }

    usize off = 0;
    if (mul_overflow(s_rows[0], s_cols[0], off) || off > c.size()) {
        return ErrorCode::InvalidArgument;
    }
    const i32 steps = n_max - 1 - level;
    for (i32 k = 0; k < steps; ++k) {
        const usize idx = 1 + as<usize>(k);
        usize bn = 0;
        usize three_bn = 0;
        if (mul_overflow(s_rows[idx], s_cols[idx], bn) ||
            mul_overflow(as<usize>(3), bn, three_bn) || three_bn > c.size() - off) {
            return ErrorCode::InvalidArgument;
        }
        off += three_bn;
    }

    const usize idx = as<usize>(n_max - level);
    const usize dr = s_rows[idx];
    const usize dc = s_cols[idx];
    usize dn = 0;
    usize kind_off = 0;
    if (dr == 0 || dc == 0 || mul_overflow(dr, dc, dn) || mul_overflow(kind_idx, dn, kind_off) ||
        kind_off > c.size() - off) {
        return ErrorCode::InvalidArgument;
    }
    off += kind_off;
    if (dn > c.size() - off) {
        return ErrorCode::InvalidArgument;
    }

    Idwt2Result res(Array<f64>(alloc), dr, dc);
    res.out.resize(dn);
    for (usize i = 0; i < dn; ++i) {
        res.out[i] = c[off + i];
    }
    return res;
}

i32 haar_max_level(usize n) noexcept {
    i32 k = 0;
    while (n > 1 && (n & 1u) == 0u) {
        ++k;
        n >>= 1;
    }
    return k;
}

Error haar_step(ArrayRef<f64> x, MutArrayRef<f64> a_out, MutArrayRef<f64> d_out) noexcept {
    return haar_step(x, false, a_out, d_out);
}

Error haar_step(ArrayRef<f64> x, bool integer_lifting, MutArrayRef<f64> a_out,
                MutArrayRef<f64> d_out) noexcept {
    if ((x.size() & 1u) != 0u) {
        return ErrorCode::InvalidArgument;
    }
    const usize h = x.size() / 2;
    if (a_out.size() < h || d_out.size() < h) {
        return ErrorCode::InvalidArgument;
    }
    if (integer_lifting) {
        for (usize i = 0; i < h; ++i) {
            const f64 x0 = x[2 * i];
            const f64 x1 = x[2 * i + 1];
            const f64 dv = x1 - x0;
            d_out[i] = dv;
            a_out[i] = x0 + keel::floor(dv * 0.5);
        }
    } else {
        for (usize i = 0; i < h; ++i) {
            const f64 x0 = x[2 * i];
            const f64 x1 = x[2 * i + 1];
            a_out[i] = (x0 + x1) * kInvSqrt2;
            d_out[i] = (x1 - x0) * kInvSqrt2;
        }
    }
    return Error::ok();
}

Error haar_step(ArrayRef<c64> x, MutArrayRef<c64> a_out, MutArrayRef<c64> d_out) noexcept {
    if ((x.size() & 1u) != 0u) {
        return ErrorCode::InvalidArgument;
    }
    const usize h = x.size() / 2;
    if (a_out.size() < h || d_out.size() < h) {
        return ErrorCode::InvalidArgument;
    }
    for (usize i = 0; i < h; ++i) {
        const c64 x0 = x[2 * i];
        const c64 x1 = x[2 * i + 1];
        a_out[i] = (x0 + x1) * kInvSqrt2;
        d_out[i] = (x1 - x0) * kInvSqrt2;
    }
    return Error::ok();
}

Error ihaar_step(ArrayRef<f64> a, ArrayRef<f64> d, MutArrayRef<f64> x_out) noexcept {
    return ihaar_step(a, d, false, x_out);
}

Error ihaar_step(ArrayRef<f64> a, ArrayRef<f64> d, bool integer_lifting,
                 MutArrayRef<f64> x_out) noexcept {
    const usize h = a.size();
    if (d.size() != h || h > Limits<usize>::kMax / 2 || x_out.size() < 2 * h) {
        return ErrorCode::InvalidArgument;
    }
    if (integer_lifting) {
        for (usize i = 0; i < h; ++i) {
            const f64 ai = a[i];
            const f64 di = d[i];
            const f64 x0 = ai - keel::floor(di * 0.5);
            x_out[2 * i] = x0;
            x_out[2 * i + 1] = x0 + di;
        }
    } else {
        for (usize i = 0; i < h; ++i) {
            const f64 ai = a[i];
            const f64 di = d[i];
            x_out[2 * i] = (ai - di) * kInvSqrt2;
            x_out[2 * i + 1] = (ai + di) * kInvSqrt2;
        }
    }
    return Error::ok();
}

Error ihaar_step(ArrayRef<c64> a, ArrayRef<c64> d, MutArrayRef<c64> x_out) noexcept {
    const usize h = a.size();
    if (d.size() != h || h > Limits<usize>::kMax / 2 || x_out.size() < 2 * h) {
        return ErrorCode::InvalidArgument;
    }
    for (usize i = 0; i < h; ++i) {
        const c64 ai = a[i];
        const c64 di = d[i];
        x_out[2 * i] = (ai - di) * kInvSqrt2;
        x_out[2 * i + 1] = (ai + di) * kInvSqrt2;
    }
    return Error::ok();
}

Error dyaddown_1d(ArrayRef<f64> x, MutArrayRef<f64> out) noexcept {
    return dyaddown_1d(x, false, out);
}

Error dyaddown_1d(ArrayRef<f64> x, bool keep_odd, MutArrayRef<f64> out) noexcept {
    const usize n = x.size();
    const usize out_n = keep_odd ? (n / 2 + (n & 1u)) : (n / 2);
    if (out.size() < out_n) {
        return ErrorCode::InvalidArgument;
    }
    const usize start = keep_odd ? 0 : 1;
    for (usize k = 0; k < out_n; ++k) {
        out[k] = x[start + 2 * k];
    }
    return Error::ok();
}

Error dyadup_1d(ArrayRef<f64> x, MutArrayRef<f64> out) noexcept {
    return dyadup_1d(x, false, out);
}

Error dyadup_1d(ArrayRef<f64> x, bool pad_ends, MutArrayRef<f64> out) noexcept {
    const usize n = x.size();
    if (n == 0) {
        return ErrorCode::InvalidArgument;
    }
    if (n > (Limits<usize>::kMax - 1) / 2) {
        return ErrorCode::Overflow;
    }
    const usize out_n = pad_ends ? (2 * n + 1) : (2 * n - 1);
    if (out.size() < out_n) {
        return ErrorCode::InvalidArgument;
    }
    // Reverse iteration preserves x even when out aliases x in-place.
    if (pad_ends) {
        out[2 * n] = 0.0;
        for (usize i = n; i > 0; --i) {
            const usize k = i - 1;
            const f64 v = x[k];
            out[2 * k + 1] = v;
            out[2 * k] = 0.0;
        }
    } else {
        for (usize i = n; i > 0; --i) {
            const usize k = i - 1;
            const f64 v = x[k];
            out[2 * k] = v;
            if (k > 0) {
                out[2 * k - 1] = 0.0;
            }
        }
    }
    return Error::ok();
}

Error dyaddown_2d(MatRef<f64> x, bool keep_odd, DyadAxis axis, MutMatRef<f64> out) noexcept {
    const usize rows = x.rows();
    const usize cols = x.cols();
    const usize out_r_sub = keep_odd ? (rows / 2u + (rows & 1u)) : (rows / 2u);
    const usize out_c_sub = keep_odd ? (cols / 2u + (cols & 1u)) : (cols / 2u);
    const usize res_r = (axis == DyadAxis::Cols) ? rows : out_r_sub;
    const usize res_c = (axis == DyadAxis::Rows) ? cols : out_c_sub;
    if (out.rows() != res_r || out.cols() != res_c) return ErrorCode::InvalidArgument;
    if (res_r == 0u || res_c == 0u) return Error::ok();

    const usize start_r = keep_odd ? 0u : 1u;
    const usize start_c = keep_odd ? 0u : 1u;
    const f64* src = x.data();
    f64* dst = out.data();

    if (axis == DyadAxis::Cols) {
        for (usize kc = 0u; kc < res_c; ++kc) {
            const usize sc = start_c + 2u * kc;
            for (usize r = 0u; r < rows; ++r) {
                dst[kc * res_r + r] = src[sc * rows + r];
            }
        }
    } else if (axis == DyadAxis::Rows) {
        for (usize c = 0u; c < cols; ++c) {
            for (usize kr = 0u; kr < res_r; ++kr) {
                const usize sr = start_r + 2u * kr;
                dst[c * res_r + kr] = src[c * rows + sr];
            }
        }
    } else {
        for (usize kc = 0u; kc < res_c; ++kc) {
            const usize sc = start_c + 2u * kc;
            for (usize kr = 0u; kr < res_r; ++kr) {
                const usize sr = start_r + 2u * kr;
                dst[kc * res_r + kr] = src[sc * rows + sr];
            }
        }
    }
    return Error::ok();
}

Error dyadup_2d(MatRef<f64> x, bool pad_ends, DyadAxis axis, MutMatRef<f64> out) noexcept {
    const usize rows = x.rows();
    const usize cols = x.cols();
    const usize out_r_up = (rows == 0u) ? 0u : (pad_ends ? (2u * rows + 1u) : (2u * rows - 1u));
    const usize out_c_up = (cols == 0u) ? 0u : (pad_ends ? (2u * cols + 1u) : (2u * cols - 1u));
    const usize res_r = (axis == DyadAxis::Cols) ? rows : out_r_up;
    const usize res_c = (axis == DyadAxis::Rows) ? cols : out_c_up;
    if (out.rows() != res_r || out.cols() != res_c) return ErrorCode::InvalidArgument;
    if (res_r == 0u || res_c == 0u) return Error::ok();

    const usize start_r = pad_ends ? 1u : 0u;
    const usize start_c = pad_ends ? 1u : 0u;
    const f64* src = x.data();
    f64* dst = out.data();
    for (usize i = 0u; i < res_r * res_c; ++i) dst[i] = 0.0;

    if (axis == DyadAxis::Cols) {
        for (usize c = 0u; c < cols; ++c) {
            const usize dc = start_c + 2u * c;
            for (usize r = 0u; r < rows; ++r) {
                dst[dc * res_r + r] = src[c * rows + r];
            }
        }
    } else if (axis == DyadAxis::Rows) {
        for (usize c = 0u; c < cols; ++c) {
            for (usize r = 0u; r < rows; ++r) {
                const usize dr = start_r + 2u * r;
                dst[c * res_r + dr] = src[c * rows + r];
            }
        }
    } else {
        for (usize c = 0u; c < cols; ++c) {
            const usize dc = start_c + 2u * c;
            for (usize r = 0u; r < rows; ++r) {
                const usize dr = start_r + 2u * r;
                dst[dc * res_r + dr] = src[c * rows + r];
            }
        }
    }
    return Error::ok();
}

} // namespace stem::wavelet
