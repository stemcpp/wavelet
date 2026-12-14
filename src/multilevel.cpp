#include "stem/wavelet.h"

#include "keel/algo.h"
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
    return upcoef(x, fb.lo_r.as_ref(), fb.hi_r.as_ref(), is_detail, level, target_len, alloc);
}

Result<Array<f64>> upcoef(ArrayRef<f64> x, ArrayRef<f64> lo_r, ArrayRef<f64> hi_r, bool is_detail,
                          i32 level, i64 target_len, Allocator* alloc) {
    if (level < 0 || x.empty() || lo_r.empty() || hi_r.empty() || target_len == 0) {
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
            const ArrayRef<f64> filt = (i == 0 && is_detail) ? hi_r : lo_r;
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
    return wavedec2(x, level, fb.lo_d.as_ref(), fb.hi_d.as_ref(), alloc);
}

Result<Wavedec2Result> wavedec2(MatRef<f64> x, i32 level, ArrayRef<f64> lo_d, ArrayRef<f64> hi_d,
                                Allocator* alloc) {
    if (level < 1 || x.empty() || lo_d.size() < 2 || hi_d.size() != lo_d.size()) {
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
                        dwt2(MatRef<f64>(running.as_ref(), cur_r, cur_c), lo_d, hi_d,
                             ExtendMode::Sym, scratch.allocator()));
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
    return appcoef2(c, s_rows, s_cols, fb.lo_r.as_ref(), fb.hi_r.as_ref(), level, alloc);
}

Result<Idwt2Result> appcoef2(ArrayRef<f64> c, ArrayRef<usize> s_rows, ArrayRef<usize> s_cols,
                             ArrayRef<f64> lo_r, ArrayRef<f64> hi_r, i32 level, Allocator* alloc) {
    if (s_rows.size() < 3 || s_cols.size() != s_rows.size() ||
        s_rows.size() > as<usize>(Limits<i32>::kMax)) {
        return ErrorCode::InvalidArgument;
    }
    const i32 n_max = as<i32>(s_rows.size()) - 2;
    const i32 target = (level < 0) ? n_max : level;
    if (target < 0 || target > n_max) {
        return ErrorCode::InvalidArgument;
    }
    if (target < n_max && (lo_r.size() < 2 || hi_r.size() != lo_r.size())) {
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
                        idwt2(ca_m, ch_m, cv_m, cd_m, lo_r, hi_r, as<i64>(tgt_r), as<i64>(tgt_c),
                              ExtendMode::Sym,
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
    return appcoef2(c, s_rows, s_cols, fb.lo_r.as_ref(), fb.hi_r.as_ref(), 0, alloc);
}

Result<Idwt2Result> waverec2(ArrayRef<f64> c, ArrayRef<usize> s_rows, ArrayRef<usize> s_cols,
                             ArrayRef<f64> lo_r, ArrayRef<f64> hi_r, Allocator* alloc) {
    return appcoef2(c, s_rows, s_cols, lo_r, hi_r, 0, alloc);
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

Result<Array<usize>> parse_bookkeeping_1d(ArrayRef<f64> l_raw, Allocator* alloc) {
    const usize n = l_raw.size();
    Array<usize> out(alloc);
    out.resize(n);
    for (usize i = 0u; i < n; ++i) {
        const f64 v = l_raw[i];
        if (!keel::is_finite(v) || v < 0.0 || keel::floor(v) != v || v > 9007199254740992.0) {
            return ErrorCode::InvalidArgument;
        }
        out[i] = as<usize>(v);
    }
    return out;
}

usize bookkeeping_1d_needed(ArrayRef<usize> l) noexcept {
    if (l.size() < 2u) return 0u;
    usize sum = 0u;
    const usize limit = l.size() - 1u;
    for (usize i = 0u; i < limit; ++i) {
        sum += l[i];
    }
    return sum;
}

Result<Bookkeeping2D> parse_bookkeeping_2d(MatRef<f64> s_raw, Allocator* alloc) {
    const usize r = s_raw.rows();
    if (s_raw.cols() != 2u || r < 3u) {
        return ErrorCode::InvalidArgument;
    }
    Bookkeeping2D out(alloc);
    out.rows.resize(r);
    out.cols.resize(r);
    const f64* p = s_raw.data();
    for (usize i = 0u; i < r; ++i) {
        const f64 rv = p[i];
        const f64 cv = p[r + i];
        if (!keel::is_finite(rv) || rv < 0.0 || keel::floor(rv) != rv || rv > 9007199254740992.0 ||
            !keel::is_finite(cv) || cv < 0.0 || keel::floor(cv) != cv || cv > 9007199254740992.0) {
            return ErrorCode::InvalidArgument;
        }
        out.rows[i] = as<usize>(rv);
        out.cols[i] = as<usize>(cv);
    }
    return out;
}

Error pack_bookkeeping_2d(ArrayRef<usize> s_rows, ArrayRef<usize> s_cols, MutMatRef<f64> s_out) noexcept {
    const usize r = s_rows.size();
    if (s_cols.size() != r || s_out.rows() != r || s_out.cols() != 2u) {
        return ErrorCode::InvalidArgument;
    }
    f64* p = s_out.data();
    for (usize i = 0u; i < r; ++i) {
        p[i] = as<f64>(s_rows[i]);
        p[r + i] = as<f64>(s_cols[i]);
    }
    return Error::ok();
}

Result<SubbandSlice2D> detcoef2_slice(ArrayRef<usize> s_rows, ArrayRef<usize> s_cols,
                                      Detail2D kind, i32 level_1based) noexcept {
    const usize kind_idx = as<usize>(kind);
    if (kind_idx > 2u || s_rows.size() < 3u || s_cols.size() != s_rows.size() ||
        s_rows.size() > as<usize>(Limits<i32>::kMax)) {
        return ErrorCode::InvalidArgument;
    }
    const i32 n_max = as<i32>(s_rows.size()) - 2;
    if (level_1based < 1 || level_1based > n_max) {
        return ErrorCode::InvalidArgument;
    }

    usize off = 0u;
    if (mul_overflow(s_rows[0], s_cols[0], off)) {
        return ErrorCode::Overflow;
    }
    for (i32 lev = n_max; lev > level_1based; --lev) {
        const usize idx = as<usize>(n_max - lev + 1);
        usize bn = 0u;
        usize three_bn = 0u;
        if (mul_overflow(s_rows[idx], s_cols[idx], bn) ||
            mul_overflow(as<usize>(3), bn, three_bn) || three_bn > Limits<usize>::kMax - off) {
            return ErrorCode::Overflow;
        }
        off += three_bn;
    }

    const usize idx = as<usize>(n_max - level_1based + 1);
    const usize dr = s_rows[idx];
    const usize dc = s_cols[idx];
    usize dn = 0u;
    usize kind_off = 0u;
    if (mul_overflow(dr, dc, dn) || mul_overflow(kind_idx, dn, kind_off) ||
        kind_off > Limits<usize>::kMax - off) {
        return ErrorCode::Overflow;
    }
    off += kind_off;
    return SubbandSlice2D{off, dr, dc};
}

Result<SubbandSlice2D> detcoef2_compact_slice(ArrayRef<usize> s_rows, ArrayRef<usize> s_cols,
                                              i32 level_1based) noexcept {
    KEEL_TRY_ASSIGN(SubbandSlice2D sl,
                    detcoef2_slice(s_rows, s_cols, Detail2D::Horizontal, level_1based));
    usize band_n = 0u;
    usize three_n = 0u;
    if (mul_overflow(sl.rows, sl.cols, band_n) ||
        mul_overflow(as<usize>(3), band_n, three_n)) {
        return ErrorCode::Overflow;
    }
    return SubbandSlice2D{sl.offset, 1u, three_n};
}

Result<HaartPyramidReal> haart_pyramid(MatRef<f64> x, i32 level, bool integer_lifting,
                                     Allocator* alloc) {
    if (x.empty() || level < 0) {
        return ErrorCode::InvalidArgument;
    }
    const usize rows = x.rows();
    const usize cols = x.cols();
    if (rows < 2u || (rows & 1u) != 0u) {
        return ErrorCode::InvalidArgument;
    }
    const i32 max_lev = haar_max_level(rows);
    const i32 lev = (level == 0) ? max_lev : level;
    if (lev < 1 || lev > max_lev) {
        return ErrorCode::OutOfRange;
    }

    ArenaTemp scratch = keel::get_scratch(alloc);
    usize cur_len = rows;
    Array<f64> cur(rows * cols, 0.0, scratch.allocator());
    keel::copy_n(x.data(), rows * cols, cur.data());

    HaartPyramidReal out(alloc);
    out.cols = cols;
    out.details.reserve(as<usize>(lev));
    out.detail_rows.reserve(as<usize>(lev));

    for (i32 k = 0; k < lev; ++k) {
        const usize h = cur_len / 2u;
        const bool is_last = (k + 1 == lev);
        Array<f64> a_next(h * cols, 0.0, is_last ? alloc : scratch.allocator());
        Array<f64> d_next(h * cols, 0.0, alloc);
        for (usize c = 0u; c < cols; ++c) {
            KEEL_TRY(haar_step(ArrayRef<f64>(cur.data() + c * cur_len, cur_len), integer_lifting,
                               MutArrayRef<f64>(a_next.data() + c * h, h),
                               MutArrayRef<f64>(d_next.data() + c * h, h)));
        }
        out.detail_rows.push_back(h);
        out.details.push_back(move(d_next));
        cur = move(a_next);
        cur_len = h;
    }
    out.a_rows = cur_len;
    out.a = move(cur);
    return out;
}

Result<HaartPyramidCplx> haart_pyramid(MatRef<c64> x, i32 level, Allocator* alloc) {
    if (x.empty() || level < 0) {
        return ErrorCode::InvalidArgument;
    }
    const usize rows = x.rows();
    const usize cols = x.cols();
    if (rows < 2u || (rows & 1u) != 0u) {
        return ErrorCode::InvalidArgument;
    }
    const i32 max_lev = haar_max_level(rows);
    const i32 lev = (level == 0) ? max_lev : level;
    if (lev < 1 || lev > max_lev) {
        return ErrorCode::OutOfRange;
    }

    ArenaTemp scratch = keel::get_scratch(alloc);
    usize cur_len = rows;
    Array<c64> cur(rows * cols, c64(0.0, 0.0), scratch.allocator());
    keel::copy_n(x.data(), rows * cols, cur.data());

    HaartPyramidCplx out(alloc);
    out.cols = cols;
    out.details.reserve(as<usize>(lev));
    out.detail_rows.reserve(as<usize>(lev));

    for (i32 k = 0; k < lev; ++k) {
        const usize h = cur_len / 2u;
        const bool is_last = (k + 1 == lev);
        Array<c64> a_next(h * cols, c64(0.0, 0.0), is_last ? alloc : scratch.allocator());
        Array<c64> d_next(h * cols, c64(0.0, 0.0), alloc);
        for (usize c = 0u; c < cols; ++c) {
            KEEL_TRY(haar_step(ArrayRef<c64>(cur.data() + c * cur_len, cur_len),
                               MutArrayRef<c64>(a_next.data() + c * h, h),
                               MutArrayRef<c64>(d_next.data() + c * h, h)));
        }
        out.detail_rows.push_back(h);
        out.details.push_back(move(d_next));
        cur = move(a_next);
        cur_len = h;
    }
    out.a_rows = cur_len;
    out.a = move(cur);
    return out;
}

Result<Mat2DResult<f64>> ihaart_pyramid(MatRef<f64> a, ArrayRef<MatRef<f64>> details,
                                        i32 zero_levels, bool integer_lifting,
                                        Allocator* alloc) {
    if (a.empty() || details.empty() || zero_levels < 0 ||
        zero_levels >= as<i32>(details.size())) {
        return ErrorCode::InvalidArgument;
    }
    const usize ncols = a.cols();
    usize cur_len = a.rows();
    const usize n_levels = details.size();

    ArenaTemp scratch = keel::get_scratch(alloc);
    Array<f64> cur(cur_len * ncols, 0.0, scratch.allocator());
    keel::copy_n(a.data(), cur_len * ncols, cur.data());

    for (usize l_rev = n_levels; l_rev >= 1u; --l_rev) {
        const usize idx = l_rev - 1u;
        const MatRef<f64> det = details[idx];
        if (det.empty() || det.rows() != cur_len || det.cols() != ncols) {
            return ErrorCode::InvalidData;
        }
        const bool zero = (idx < as<usize>(zero_levels));
        Array<f64> zero_buf(zero ? cur_len : 0u, 0.0, scratch.allocator());
        const usize out_len = cur_len * 2u;
        const bool is_last = (l_rev == 1u);
        Array<f64> next_a(out_len * ncols, 0.0, is_last ? alloc : scratch.allocator());
        for (usize c = 0u; c < ncols; ++c) {
            const ArrayRef<f64> d_col = zero
                ? zero_buf.as_ref()
                : ArrayRef<f64>(det.data() + c * cur_len, cur_len);
            KEEL_TRY(ihaar_step(ArrayRef<f64>(cur.data() + c * cur_len, cur_len), d_col,
                                integer_lifting,
                                MutArrayRef<f64>(next_a.data() + c * out_len, out_len)));
        }
        cur = move(next_a);
        cur_len = out_len;
    }

    return Mat2DResult<f64>(move(cur), cur_len, ncols);
}

Result<Mat2DResult<c64>> ihaart_pyramid(MatRef<c64> a, ArrayRef<MatRef<f64>> details,
                                        i32 zero_levels, Allocator* alloc) {
    if (a.empty() || details.empty() || zero_levels < 0 ||
        zero_levels >= as<i32>(details.size())) {
        return ErrorCode::InvalidArgument;
    }
    const usize ncols = a.cols();
    usize cur_len = a.rows();
    const usize n_levels = details.size();

    ArenaTemp scratch = keel::get_scratch(alloc);
    Array<c64> cur(cur_len * ncols, c64(0.0, 0.0), scratch.allocator());
    keel::copy_n(a.data(), cur_len * ncols, cur.data());

    for (usize l_rev = n_levels; l_rev >= 1u; --l_rev) {
        const usize idx = l_rev - 1u;
        const MatRef<f64> det = details[idx];
        if (det.empty() || det.rows() != cur_len || det.cols() != ncols) {
            return ErrorCode::InvalidData;
        }
        const bool zero = (idx < as<usize>(zero_levels));
        Array<c64> d_col(cur_len, c64(0.0, 0.0), scratch.allocator());
        const usize out_len = cur_len * 2u;
        const bool is_last = (l_rev == 1u);
        Array<c64> next_a(out_len * ncols, c64(0.0, 0.0), is_last ? alloc : scratch.allocator());
        for (usize c = 0u; c < ncols; ++c) {
            if (!zero) {
                for (usize r = 0u; r < cur_len; ++r) {
                    d_col[r] = c64(det.data()[c * cur_len + r], 0.0);
                }
            }
            KEEL_TRY(ihaar_step(ArrayRef<c64>(cur.data() + c * cur_len, cur_len), d_col.as_ref(),
                                MutArrayRef<c64>(next_a.data() + c * out_len, out_len)));
        }
        cur = move(next_a);
        cur_len = out_len;
    }

    return Mat2DResult<c64>(move(cur), cur_len, ncols);
}

Result<WpTree> wpdec_tree(ArrayRef<f64> x, i32 depth, const FilterBank& fb, EntropyKind ent_kind,
                          f64 ent_param, Allocator* alloc) {
    if (x.empty() || depth < 1 || depth > 20 || fb.lo_d.size() < 2u ||
        fb.hi_d.size() != fb.lo_d.size()) {
        return ErrorCode::InvalidArgument;
    }
    const usize total_nodes = (as<usize>(1) << (depth + 1)) - 1u;
    const usize first_leaf = (as<usize>(1) << depth) - 1u;

    WpTree t(alloc);
    t.depth = depth;
    t.nodes.resize(total_nodes);
    t.has_node.assign(total_nodes, as<u8>(0u));
    t.is_leaf.assign(total_nodes, 0.0);
    t.entropy.assign(total_nodes, 0.0);

    t.nodes[0].assign(x);
    t.has_node[0] = as<u8>(1u);
    t.entropy[0] = entropy(x, ent_kind, ent_param);

    for (usize k = 0u; k < first_leaf; ++k) {
        KEEL_TRY_ASSIGN(Dwt1Result d, dwt(t.nodes[k].as_ref(), fb.lo_d.as_ref(),
                                          fb.hi_d.as_ref(), alloc));
        const usize left = 2u * k + 1u;
        const usize right = 2u * k + 2u;
        t.nodes[left] = move(d.ca);
        t.nodes[right] = move(d.cd);
        t.has_node[left] = as<u8>(1u);
        t.has_node[right] = as<u8>(1u);
        t.entropy[left] = entropy(t.nodes[left].as_ref(), ent_kind, ent_param);
        t.entropy[right] = entropy(t.nodes[right].as_ref(), ent_kind, ent_param);
    }
    for (usize k = first_leaf; k < total_nodes; ++k) {
        t.is_leaf[k] = 1.0;
    }
    return t;
}

Result<Array<f64>> wprec_tree(const WpTree& tree, const FilterBank& fb, Allocator* alloc) {
    const usize num_nodes = tree.nodes.size();
    if (num_nodes == 0u || tree.has_node.size() != num_nodes ||
        tree.is_leaf.size() != num_nodes || fb.lo_r.size() < 2u ||
        fb.hi_r.size() != fb.lo_r.size()) {
        return ErrorCode::InvalidArgument;
    }

    ArenaTemp scratch = keel::get_scratch(alloc);
    Array<Array<f64>> rec(scratch.allocator());
    Array<u8> has_rec(num_nodes, as<u8>(0u), scratch.allocator());
    rec.resize(num_nodes);
    for (usize k = 0u; k < num_nodes; ++k) {
        if (tree.has_node[k] != 0u) {
            rec[k].assign(tree.nodes[k].as_ref());
            has_rec[k] = as<u8>(1u);
        }
    }

    for (usize k = num_nodes; k-- > 0u;) {
        if (has_rec[k] == 0u || tree.is_leaf[k] != 0.0) {
            continue;
        }
        const usize left = 2u * k + 1u;
        const usize right = 2u * k + 2u;
        if (left < num_nodes && right < num_nodes && has_rec[left] != 0u &&
            has_rec[right] != 0u) {
            const i64 tgt_len = as<i64>(rec[k].size());
            Allocator* step_alloc = (k == 0u) ? alloc : scratch.allocator();
            KEEL_TRY_ASSIGN(rec[k], idwt(rec[left].as_ref(), rec[right].as_ref(),
                                         fb.lo_r.as_ref(), fb.hi_r.as_ref(), tgt_len,
                                         step_alloc));
        }
    }
    if (has_rec[0] == 0u) {
        return ErrorCode::InvalidArgument;
    }
    Array<f64> out(alloc);
    out.assign(rec[0].as_ref());
    return out;
}

Result<WpspltTreeResult> wpsplt_tree(const WpTree& tree, usize node_idx, const FilterBank& fb,
                                     EntropyKind ent_kind, f64 ent_param, Allocator* alloc) {
    const usize old_total = tree.nodes.size();
    if (node_idx >= old_total || tree.has_node.size() != old_total ||
        tree.is_leaf.size() != old_total || tree.entropy.size() != old_total ||
        tree.has_node[node_idx] == 0u) {
        return ErrorCode::NotFound;
    }
    if (tree.is_leaf[node_idx] == 0.0) {
        return ErrorCode::InvalidArgument;
    }

    const usize left = 2u * node_idx + 1u;
    const usize right = 2u * node_idx + 2u;
    i32 depth = tree.depth;
    usize new_total = old_total;
    while (right >= new_total) {
        if (depth >= 20) return ErrorCode::Overflow;
        ++depth;
        new_total = (as<usize>(1) << (depth + 1)) - 1u;
    }

    WpspltTreeResult res(alloc);
    res.tree.depth = depth;
    res.tree.nodes.resize(new_total);
    res.tree.has_node.assign(new_total, as<u8>(0u));
    res.tree.is_leaf.assign(new_total, 0.0);
    res.tree.entropy.assign(new_total, 0.0);

    for (usize k = 0u; k < old_total; ++k) {
        if (tree.has_node[k] != 0u) {
            res.tree.nodes[k].assign(tree.nodes[k].as_ref());
            res.tree.has_node[k] = as<u8>(1u);
        }
        res.tree.is_leaf[k] = tree.is_leaf[k];
        res.tree.entropy[k] = tree.entropy[k];
    }

    KEEL_TRY_ASSIGN(Dwt1Result d, dwt(res.tree.nodes[node_idx].as_ref(), fb.lo_d.as_ref(),
                                      fb.hi_d.as_ref(), alloc));
    res.ca.assign(d.ca.as_ref());
    res.cd.assign(d.cd.as_ref());

    res.tree.is_leaf[node_idx] = 0.0;
    res.tree.is_leaf[left] = 1.0;
    res.tree.is_leaf[right] = 1.0;
    res.tree.has_node[left] = as<u8>(1u);
    res.tree.has_node[right] = as<u8>(1u);
    res.tree.nodes[left] = move(d.ca);
    res.tree.nodes[right] = move(d.cd);
    res.tree.entropy[left] = entropy(res.tree.nodes[left].as_ref(), ent_kind, ent_param);
    res.tree.entropy[right] = entropy(res.tree.nodes[right].as_ref(), ent_kind, ent_param);
    return res;
}

Result<BestTreeResult> besttree_prune(const WpTree& tree, Allocator* alloc) {
    const usize num_nodes = tree.nodes.size();
    if (num_nodes == 0u || tree.has_node.size() != num_nodes ||
        tree.is_leaf.size() != num_nodes || tree.entropy.size() != num_nodes) {
        return ErrorCode::InvalidArgument;
    }

    BestTreeResult res(alloc);
    res.tree.depth = tree.depth;
    res.tree.nodes.resize(num_nodes);
    res.tree.has_node.assign(tree.has_node.as_ref());
    res.tree.is_leaf.assign(tree.is_leaf.as_ref());
    res.tree.entropy.assign(tree.entropy.as_ref());
    for (usize k = 0u; k < num_nodes; ++k) {
        if (tree.has_node[k] != 0u) {
            res.tree.nodes[k].assign(tree.nodes[k].as_ref());
        }
    }

    ArenaTemp scratch = keel::get_scratch(alloc);
    Array<usize> stack(scratch.allocator());

    for (usize k = num_nodes; k-- > 0u;) {
        if (res.tree.has_node[k] == 0u || res.tree.is_leaf[k] != 0.0) {
            continue;
        }
        const usize left = 2u * k + 1u;
        const usize right = 2u * k + 2u;
        if (left < num_nodes && right < num_nodes &&
            res.tree.has_node[left] != 0u && res.tree.has_node[right] != 0u) {
            const f64 child_ent = res.tree.entropy[left] + res.tree.entropy[right];
            if (child_ent < res.tree.entropy[k]) {
                res.tree.entropy[k] = child_ent;
            } else {
                res.tree.is_leaf[k] = 1.0;
                stack.clear();
                stack.push_back(left);
                stack.push_back(right);
                while (!stack.empty()) {
                    const usize u = stack.back();
                    stack.pop_back();
                    if (u >= num_nodes || res.tree.has_node[u] == 0u) continue;
                    res.tree.has_node[u] = as<u8>(0u);
                    res.tree.nodes[u].clear();
                    res.tree.is_leaf[u] = 0.0;
                    const usize ul = 2u * u + 1u;
                    const usize ur = 2u * u + 2u;
                    if (ul < num_nodes) stack.push_back(ul);
                    if (ur < num_nodes) stack.push_back(ur);
                }
            }
        }
    }

    for (usize k = 0u; k < num_nodes; ++k) {
        if (res.tree.has_node[k] != 0u) {
            res.active_entropy.push_back(res.tree.entropy[k]);
        }
    }
    return res;
}

} // namespace stem::wavelet
