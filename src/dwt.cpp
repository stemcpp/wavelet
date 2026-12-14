#include "stem/wavelet.h"

#include "keel/arena.h"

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

Array<f64> conv_full(ArrayRef<f64> a, ArrayRef<f64> b, Allocator* alloc) {
    Array<f64> y(alloc);
    if (a.empty() || b.empty()) return y;
    if (a.size() > Limits<usize>::kMax - (b.size() - 1)) return y;
    const usize out_n = a.size() + b.size() - 1;
    y.resize(out_n);
    for (usize i = 0; i < out_n; ++i) y[i] = 0.0;
    for (usize i = 0; i < a.size(); ++i) {
        const f64 ai = a[i];
        for (usize j = 0; j < b.size(); ++j) {
            y[i + j] += ai * b[j];
        }
    }
    return y;
}

template <typename T>
[[nodiscard]] bool resolve_idwt2_dims(MatRef<T> ca, MatRef<T> ch, MatRef<T> cv, MatRef<T> cd,
                                      usize& out_rows, usize& out_cols) noexcept {
    const MatRef<T> bands[4] = {ca, ch, cv, cd};
    out_rows = 0u;
    out_cols = 0u;
    bool found = false;
    for (usize i = 0u; i < 4u; ++i) {
        if (!bands[i].empty()) {
            if (!found) {
                out_rows = bands[i].rows();
                out_cols = bands[i].cols();
                found = true;
            } else if (bands[i].rows() != out_rows || bands[i].cols() != out_cols) {
                return false;
            }
        }
    }
    return found;
}

} // namespace

Result<Dwt1Result> dwt(ArrayRef<f64> x, ArrayRef<f64> lo_d, ArrayRef<f64> hi_d, Allocator* alloc) {
    return dwt(x, lo_d, hi_d, ExtendMode::Sym, alloc);
}

Result<Dwt1Result> dwt(ArrayRef<f64> x, ArrayRef<f64> lo_d, ArrayRef<f64> hi_d, ExtendMode mode,
                       Allocator* alloc) {
    const usize lf = lo_d.size();
    const usize n = x.size();
    if (lf < 2 || hi_d.size() != lf || n == 0) {
        return ErrorCode::InvalidArgument;
    }

    const usize pad = (mode == ExtendMode::Per) ? (lf / 2u) : (lf - 1u);
    if (pad > Limits<usize>::kMax / 2 || n > Limits<usize>::kMax - 2 * pad) {
        return ErrorCode::Overflow;
    }

    ArenaTemp scratch = keel::get_scratch(alloc);
    KEEL_TRY_ASSIGN(Array<f64> ext,
                    wextend_1d(x, as<i64>(pad), ExtendSide::Both, mode, scratch.allocator()));
    if (ext.empty()) {
        return ErrorCode::Overflow;
    }
    const usize out_len = (mode == ExtendMode::Per) ? ((n + 1u) / 2u) : ((n + lf - 1u) / 2u);

    auto conv_and_down = [&](ArrayRef<f64> h) {
        Array<f64> y = conv_full(ext.as_ref(), h, scratch.allocator());
        Array<f64> z(alloc);
        z.resize(out_len);
        for (usize k = 0; k < out_len; ++k) {
            const usize idx = lf + 2 * k;
            z[k] = (idx < y.size()) ? y[idx] : 0.0;
        }
        return z;
    };

    Dwt1Result res{conv_and_down(lo_d), conv_and_down(hi_d)};
    return res;
}

Result<Array<f64>> idwt(ArrayRef<f64> ca, ArrayRef<f64> cd, ArrayRef<f64> lo_r, ArrayRef<f64> hi_r,
                        i64 target_len, Allocator* alloc) {
    return idwt(ca, cd, lo_r, hi_r, target_len, ExtendMode::Sym, alloc);
}

Result<Array<f64>> idwt(ArrayRef<f64> ca, ArrayRef<f64> cd, ArrayRef<f64> lo_r, ArrayRef<f64> hi_r,
                        i64 target_len, ExtendMode mode, Allocator* alloc) {
    const usize lf = lo_r.size();
    if (lf < 2 || hi_r.size() != lf || target_len == 0) {
        return ErrorCode::InvalidArgument;
    }

    const usize la = ca.size();
    const usize ld = cd.size();
    if ((la == 0 && ld == 0) || (la != 0 && ld != 0 && la != ld)) {
        return ErrorCode::InvalidArgument;
    }
    const usize l = max(la, ld);
    if (l > Limits<usize>::kMax / 2 || 2 * l > Limits<usize>::kMax - lf ||
        2 * l > as<usize>(Limits<i64>::kMax) || lf > as<usize>(Limits<i64>::kMax)) {
        return ErrorCode::Overflow;
    }

    ArenaTemp scratch = keel::get_scratch(alloc);
    if (mode == ExtendMode::Per) {
        auto upsample_even = [&](ArrayRef<f64> v) {
            Array<f64> u(2 * l, 0.0, scratch.allocator());
            for (usize i = 0; i < v.size(); ++i) u[2 * i] = v[i];
            return u;
        };
        const usize pad = lf / 2u;
        Array<f64> up_a = upsample_even(ca);
        Array<f64> up_d = upsample_even(cd);
        KEEL_TRY_ASSIGN(Array<f64> ext_a, wextend_1d(up_a.as_ref(), as<i64>(pad),
                                                     ExtendSide::Both, ExtendMode::Per,
                                                     scratch.allocator()));
        KEEL_TRY_ASSIGN(Array<f64> ext_d, wextend_1d(up_d.as_ref(), as<i64>(pad),
                                                     ExtendSide::Both, ExtendMode::Per,
                                                     scratch.allocator()));
        Array<f64> y_a = conv_full(ext_a.as_ref(), lo_r, scratch.allocator());
        Array<f64> y_d = conv_full(ext_d.as_ref(), hi_r, scratch.allocator());
        const usize m = y_a.size();
        if (y_d.size() != m) {
            return ErrorCode::Overflow;
        }
        const usize nat = 2 * l;
        const usize out_n = (target_len > 0 && as<usize>(target_len) < nat)
            ? as<usize>(target_len) : nat;
        const usize offset = lf - 1u;
        Array<f64> out(alloc);
        out.resize(out_n);
        for (usize i = 0; i < out_n; ++i) {
            const usize k = offset + i;
            out[i] = (k < m) ? (y_a[k] + y_d[k]) : 0.0;
        }
        return out;
    }

    auto upsample = [&](ArrayRef<f64> v) {
        Array<f64> u(scratch.allocator());
        u.resize(2 * l);
        for (usize i = 0; i < 2 * l; ++i) u[i] = 0.0;
        for (usize i = 0; i < v.size(); ++i) u[2 * i + 1] = v[i];
        return u;
    };

    Array<f64> up_a = upsample(ca);
    Array<f64> up_d = upsample(cd);
    Array<f64> y_a = conv_full(up_a.as_ref(), lo_r, scratch.allocator());
    Array<f64> y_d = conv_full(up_d.as_ref(), hi_r, scratch.allocator());

    const usize m = y_a.size();
    if (m < 2 || y_d.size() != m) {
        return ErrorCode::Overflow;
    }
    Array<f64> y(scratch.allocator());
    y.resize(m);
    for (usize i = 0; i < m; ++i) y[i] = y_a[i] + y_d[i];

    const usize sx = m - 1;
    const i64 want = (target_len >= 0) ? target_len : (as<i64>(2 * l) - as<i64>(lf) + 2);

    usize out_n = 0;
    usize offset = 1;
    if (want <= 0 || as<usize>(want) >= sx) {
        out_n = sx;
        offset = 1;
    } else {
        out_n = as<usize>(want);
        offset = (sx - out_n) / 2 + 1;
    }

    Array<f64> out(alloc);
    out.resize(out_n);
    for (usize i = 0; i < out_n; ++i) {
        const usize k = offset + i;
        out[i] = (k < m) ? y[k] : 0.0;
    }
    return out;
}

Result<Wavedec1Result> wavedec(ArrayRef<f64> x, i32 level, const FilterBank& fb, Allocator* alloc) {
    return wavedec(x, level, fb.lo_d.as_ref(), fb.hi_d.as_ref(), alloc);
}

Result<Wavedec1Result> wavedec(ArrayRef<f64> x, i32 level, ArrayRef<f64> lo_d, ArrayRef<f64> hi_d,
                               Allocator* alloc) {
    if (level < 1 || x.empty() || lo_d.size() < 2 || hi_d.size() != lo_d.size()) {
        return ErrorCode::InvalidArgument;
    }

    const usize lv = as<usize>(level);
    ArenaTemp scratch = keel::get_scratch(alloc);
    Array<Array<f64>> details(scratch.allocator());
    details.reserve(lv);

    Array<f64> running(scratch.allocator());
    running.resize(x.size());
    for (usize i = 0; i < x.size(); ++i) running[i] = x[i];

    for (usize k = 0; k < lv; ++k) {
        KEEL_TRY_ASSIGN(Dwt1Result step,
                        dwt(running.as_ref(), lo_d, hi_d, scratch.allocator()));
        details.push_back(move(step.cd));
        running = move(step.ca);
    }

    usize total = running.size();
    for (usize k = 0; k < lv; ++k) {
        if (details[k].size() > Limits<usize>::kMax - total) {
            return ErrorCode::Overflow;
        }
        total += details[k].size();
    }

    Wavedec1Result res(alloc);
    res.l.reserve(lv + 2);
    res.l.push_back(running.size());
    for (usize k = lv; k > 0; --k) res.l.push_back(details[k - 1].size());
    res.l.push_back(x.size());

    res.c.reserve(total);
    for (usize i = 0; i < running.size(); ++i) res.c.push_back(running[i]);
    for (usize k = lv; k > 0; --k) {
        const Array<f64>& dk = details[k - 1];
        for (usize i = 0; i < dk.size(); ++i) res.c.push_back(dk[i]);
    }
    return res;
}

Result<Array<f64>> appcoef(ArrayRef<f64> c, ArrayRef<usize> l, ArrayRef<f64> lo_r,
                           ArrayRef<f64> hi_r, i32 level, Allocator* alloc) {
    return appcoef(c, l, lo_r, hi_r, level, ExtendMode::Sym, alloc);
}

Result<Array<f64>> appcoef(ArrayRef<f64> c, ArrayRef<usize> l, ArrayRef<f64> lo_r,
                           ArrayRef<f64> hi_r, i32 level, ExtendMode mode, Allocator* alloc) {
    if (l.size() < 3 || l.size() > as<usize>(Limits<i32>::kMax)) {
        return ErrorCode::InvalidArgument;
    }
    const i32 n_max = as<i32>(l.size()) - 2;
    const i32 target = (level < 0) ? n_max : level;
    if (target < 0 || target > n_max) {
        return ErrorCode::InvalidArgument;
    }
    if (target < n_max && (lo_r.size() < 2 || hi_r.size() != lo_r.size())) {
        return ErrorCode::InvalidArgument;
    }

    const usize a_len = l[0];
    if (a_len == 0 || a_len > c.size()) {
        return ErrorCode::InvalidArgument;
    }
    if (target == n_max) {
        Array<f64> running(alloc);
        running.resize(a_len);
        for (usize i = 0; i < a_len; ++i) running[i] = c[i];
        return running;
    }

    ArenaTemp scratch = keel::get_scratch(alloc);
    Array<f64> cur(scratch.allocator());
    cur.resize(a_len);
    for (usize i = 0; i < a_len; ++i) cur[i] = c[i];

    usize off = a_len;
    const usize steps = as<usize>(n_max - target);
    for (usize k = 0; k < steps; ++k) {
        const usize d_len = l[1 + k];
        if (d_len > c.size() - off) {
            return ErrorCode::InvalidArgument;
        }
        const usize rec_len = l[2 + k];
        if (rec_len == 0 || rec_len > as<usize>(Limits<i64>::kMax)) {
            return ErrorCode::InvalidArgument;
        }
        Allocator* step_alloc = (k + 1 == steps) ? alloc : scratch.allocator();
        KEEL_TRY_ASSIGN(cur, idwt(cur.as_ref(), ArrayRef<f64>(c.data() + off, d_len), lo_r, hi_r,
                                  as<i64>(rec_len), mode, step_alloc));
        off += d_len;
    }
    return cur;
}

Result<Array<f64>> waverec(ArrayRef<f64> c, ArrayRef<usize> l, const FilterBank& fb,
                           Allocator* alloc) {
    return appcoef(c, l, fb.lo_r.as_ref(), fb.hi_r.as_ref(), 0, ExtendMode::Sym, alloc);
}

Result<Array<f64>> waverec(ArrayRef<f64> c, ArrayRef<usize> l, ArrayRef<f64> lo_r,
                           ArrayRef<f64> hi_r, Allocator* alloc) {
    return appcoef(c, l, lo_r, hi_r, 0, ExtendMode::Sym, alloc);
}

Result<Array<f64>> detcoef(ArrayRef<f64> c, ArrayRef<usize> l, i32 level, Allocator* alloc) {
    if (l.size() < 3 || l.size() > as<usize>(Limits<i32>::kMax)) {
        return ErrorCode::InvalidArgument;
    }
    const i32 n_max = as<i32>(l.size()) - 2;
    if (level < 0 || level >= n_max) {
        return ErrorCode::InvalidArgument;
    }

    usize off = l[0];
    if (off > c.size()) {
        return ErrorCode::InvalidArgument;
    }
    const i32 steps = n_max - 1 - level;
    for (i32 k = 0; k < steps; ++k) {
        const usize step_len = l[1 + as<usize>(k)];
        if (step_len > c.size() - off) {
            return ErrorCode::InvalidArgument;
        }
        off += step_len;
    }
    const usize d_len = l[as<usize>(n_max - level)];
    if (d_len > c.size() - off) {
        return ErrorCode::InvalidArgument;
    }
    Array<f64> out(alloc);
    out.resize(d_len);
    for (usize i = 0; i < d_len; ++i) out[i] = c[off + i];
    return out;
}

// ============================================================================
// 2D Separable DWT / IDWT
// ============================================================================

Result<Dwt2Result> dwt2(MatRef<f64> x, const FilterBank& fb, Allocator* alloc) {
    return dwt2(x, fb.lo_d.as_ref(), fb.hi_d.as_ref(), ExtendMode::Sym, alloc);
}

Result<Dwt2Result> dwt2(MatRef<f64> x, ArrayRef<f64> lo_d, ArrayRef<f64> hi_d, ExtendMode mode,
                        Allocator* alloc) {
    if (x.empty()) {
        return ErrorCode::InvalidArgument;
    }
    const usize rows = x.rows();
    const usize cols = x.cols();
    usize total_in = 0;
    if (mul_overflow(rows, cols, total_in)) {
        return ErrorCode::Overflow;
    }

    const usize lf = lo_d.size();
    if (lf < 2 || hi_d.size() != lf) {
        return ErrorCode::InvalidArgument;
    }
    const usize pad = (mode == ExtendMode::Per) ? (lf / 2u) : (lf - 1u);
    if (cols > Limits<usize>::kMax - pad || rows > Limits<usize>::kMax - pad) {
        return ErrorCode::Overflow;
    }

    const usize out_cols = (mode == ExtendMode::Per) ? ((cols + 1u) / 2u) : ((cols + lf - 1u) / 2u);
    const usize out_rows = (mode == ExtendMode::Per) ? ((rows + 1u) / 2u) : ((rows + lf - 1u) / 2u);
    usize inter_n = 0;
    usize band_n = 0;
    if (mul_overflow(rows, out_cols, inter_n) || mul_overflow(out_rows, out_cols, band_n)) {
        return ErrorCode::Overflow;
    }

    ArenaTemp scratch = keel::get_scratch(alloc);

    // Pass 1: 1D DWT along each row -> lo_r_mat, hi_r_mat (rows x out_cols, col-major).
    Array<f64> lo_r_mat(scratch.allocator());
    Array<f64> hi_r_mat(scratch.allocator());
    lo_r_mat.resize(inter_n);
    hi_r_mat.resize(inter_n);

    Array<f64> row_buf(scratch.allocator());
    row_buf.resize(cols);
    const f64* x_ptr = x.data();
    for (usize r = 0; r < rows; ++r) {
        for (usize c = 0; c < cols; ++c) row_buf[c] = x_ptr[c * rows + r];
        KEEL_TRY_ASSIGN(Dwt1Result dr, dwt(row_buf.as_ref(), lo_d, hi_d, mode, scratch.allocator()));
        if (dr.ca.size() != out_cols || dr.cd.size() != out_cols) {
            return ErrorCode::InvalidArgument;
        }
        for (usize c = 0; c < out_cols; ++c) {
            lo_r_mat[c * rows + r] = dr.ca[c];
            hi_r_mat[c * rows + r] = dr.cd[c];
        }
    }

    // Pass 2: 1D DWT along each column of lo_r_mat (-> ca, ch) and hi_r_mat (-> cv, cd).
    Dwt2Result res(alloc);
    res.rows = out_rows;
    res.cols = out_cols;
    res.ca.resize(band_n);
    res.ch.resize(band_n);
    res.cv.resize(band_n);
    res.cd.resize(band_n);

    for (usize c = 0; c < out_cols; ++c) {
        KEEL_TRY_ASSIGN(Dwt1Result d_lo,
                        dwt(ArrayRef<f64>(lo_r_mat.data() + c * rows, rows), lo_d, hi_d, mode,
                            scratch.allocator()));
        KEEL_TRY_ASSIGN(Dwt1Result d_hi,
                        dwt(ArrayRef<f64>(hi_r_mat.data() + c * rows, rows), lo_d, hi_d, mode,
                            scratch.allocator()));
        if (d_lo.ca.size() != out_rows || d_hi.ca.size() != out_rows) {
            return ErrorCode::InvalidArgument;
        }
        for (usize r = 0; r < out_rows; ++r) {
            res.ca[c * out_rows + r] = d_lo.ca[r];
            res.ch[c * out_rows + r] = d_lo.cd[r];
            res.cv[c * out_rows + r] = d_hi.ca[r];
            res.cd[c * out_rows + r] = d_hi.cd[r];
        }
    }
    return res;
}

Result<Idwt2Result> idwt2(MatRef<f64> ca, MatRef<f64> ch, MatRef<f64> cv, MatRef<f64> cd,
                          const FilterBank& fb, i64 target_rows, i64 target_cols,
                          Allocator* alloc) {
    return idwt2(ca, ch, cv, cd, fb.lo_r.as_ref(), fb.hi_r.as_ref(), target_rows, target_cols,
                 ExtendMode::Sym, alloc);
}

Result<Idwt2Result> idwt2(MatRef<f64> ca, MatRef<f64> ch, MatRef<f64> cv, MatRef<f64> cd,
                          ArrayRef<f64> lo_r, ArrayRef<f64> hi_r, i64 target_rows,
                          i64 target_cols, ExtendMode mode, Allocator* alloc) {
    usize rows = 0u;
    usize cols = 0u;
    if (!resolve_idwt2_dims(ca, ch, cv, cd, rows, cols)) {
        return ErrorCode::InvalidArgument;
    }
    usize n_band = 0;
    if (mul_overflow(rows, cols, n_band)) {
        return ErrorCode::Overflow;
    }

    const usize lf = lo_r.size();
    if (lf < 2 || hi_r.size() != lf || target_rows == 0 || target_cols == 0) {
        return ErrorCode::InvalidArgument;
    }
    if (rows > Limits<usize>::kMax / 2 || cols > Limits<usize>::kMax / 2 ||
        2 * rows > Limits<usize>::kMax - lf || 2 * cols > Limits<usize>::kMax - lf) {
        return ErrorCode::Overflow;
    }

    auto resolved_len = [lf, mode](usize la, i64 tgt) -> usize {
        if (mode == ExtendMode::Per) {
            const usize nat = 2 * la;
            return (tgt > 0 && as<usize>(tgt) < nat) ? as<usize>(tgt) : nat;
        }
        const usize sx = 2 * la + lf - 2;
        const i64 want = (tgt >= 0) ? tgt : (as<i64>(2 * la) - as<i64>(lf) + 2);
        if (want <= 0 || as<usize>(want) >= sx) return sx;
        return as<usize>(want);
    };

    const usize out_rows = resolved_len(rows, target_rows);
    const usize out_cols = resolved_len(cols, target_cols);
    usize inter_n = 0;
    usize out_n = 0;
    if (out_rows == 0 || out_cols == 0 || mul_overflow(out_rows, cols, inter_n) ||
        mul_overflow(out_rows, out_cols, out_n)) {
        return ErrorCode::Overflow;
    }

    ArenaTemp scratch = keel::get_scratch(alloc);
    const bool any_empty = ca.empty() || ch.empty() || cv.empty() || cd.empty();
    Array<f64> zeros(any_empty ? n_band : 0u, 0.0, scratch.allocator());
    const f64* pa = ca.empty() ? zeros.data() : ca.data();
    const f64* ph = ch.empty() ? zeros.data() : ch.data();
    const f64* pv = cv.empty() ? zeros.data() : cv.data();
    const f64* pd = cd.empty() ? zeros.data() : cd.data();

    // Pass 1: 1D idwt along columns -> lo_r_mat, hi_r_mat (out_rows x cols).
    Array<f64> lo_r_mat(scratch.allocator());
    Array<f64> hi_r_mat(scratch.allocator());
    lo_r_mat.resize(inter_n);
    hi_r_mat.resize(inter_n);

    for (usize c = 0; c < cols; ++c) {
        KEEL_TRY_ASSIGN(Array<f64> col_lo,
                        idwt(ArrayRef<f64>(pa + c * rows, rows),
                             ArrayRef<f64>(ph + c * rows, rows), lo_r, hi_r,
                             as<i64>(out_rows), mode, scratch.allocator()));
        KEEL_TRY_ASSIGN(Array<f64> col_hi,
                        idwt(ArrayRef<f64>(pv + c * rows, rows),
                             ArrayRef<f64>(pd + c * rows, rows), lo_r, hi_r,
                             as<i64>(out_rows), mode, scratch.allocator()));
        if (col_lo.size() != out_rows || col_hi.size() != out_rows) {
            return ErrorCode::InvalidArgument;
        }
        for (usize r = 0; r < out_rows; ++r) {
            lo_r_mat[c * out_rows + r] = col_lo[r];
            hi_r_mat[c * out_rows + r] = col_hi[r];
        }
    }

    // Pass 2: 1D idwt along rows -> res.out (out_rows x out_cols).
    Idwt2Result res{Array<f64>(alloc), out_rows, out_cols};
    res.out.resize(out_n);
    Array<f64> row_a(scratch.allocator());
    Array<f64> row_d(scratch.allocator());
    row_a.resize(cols);
    row_d.resize(cols);

    for (usize r = 0; r < out_rows; ++r) {
        for (usize c = 0; c < cols; ++c) {
            row_a[c] = lo_r_mat[c * out_rows + r];
            row_d[c] = hi_r_mat[c * out_rows + r];
        }
        KEEL_TRY_ASSIGN(Array<f64> row_y,
                        idwt(row_a.as_ref(), row_d.as_ref(), lo_r, hi_r, as<i64>(out_cols),
                             mode, scratch.allocator()));
        if (row_y.size() != out_cols) {
            return ErrorCode::InvalidArgument;
        }
        for (usize c = 0; c < out_cols; ++c) {
            res.out[c * out_rows + r] = row_y[c];
        }
    }

    return res;
}

Result<Mat2DResult<c64>> idwt2(MatRef<c64> ca, MatRef<c64> ch, MatRef<c64> cv, MatRef<c64> cd,
                               const FilterBank& fb, i64 target_rows, i64 target_cols,
                               Allocator* alloc) {
    return idwt2(ca, ch, cv, cd, fb.lo_r.as_ref(), fb.hi_r.as_ref(), target_rows, target_cols,
                 ExtendMode::Sym, alloc);
}

Result<Mat2DResult<c64>> idwt2(MatRef<c64> ca, MatRef<c64> ch, MatRef<c64> cv, MatRef<c64> cd,
                               ArrayRef<f64> lo_r, ArrayRef<f64> hi_r, i64 target_rows,
                               i64 target_cols, ExtendMode mode, Allocator* alloc) {
    usize rows = 0u;
    usize cols = 0u;
    if (!resolve_idwt2_dims(ca, ch, cv, cd, rows, cols)) {
        return ErrorCode::InvalidArgument;
    }
    usize n_band = 0u;
    if (mul_overflow(rows, cols, n_band)) {
        return ErrorCode::Overflow;
    }

    ArenaTemp scratch = keel::get_scratch(alloc);
    Array<f64> r_ca(n_band, 0.0, scratch.allocator());
    Array<f64> r_ch(n_band, 0.0, scratch.allocator());
    Array<f64> r_cv(n_band, 0.0, scratch.allocator());
    Array<f64> r_cd(n_band, 0.0, scratch.allocator());
    Array<f64> i_ca(n_band, 0.0, scratch.allocator());
    Array<f64> i_ch(n_band, 0.0, scratch.allocator());
    Array<f64> i_cv(n_band, 0.0, scratch.allocator());
    Array<f64> i_cd(n_band, 0.0, scratch.allocator());

    auto split_band = [n_band](MatRef<c64> m, Array<f64>& re, Array<f64>& im) {
        if (m.empty()) return;
        const c64* p = m.data();
        for (usize i = 0u; i < n_band; ++i) {
            re[i] = p[i].real();
            im[i] = p[i].imag();
        }
    };
    split_band(ca, r_ca, i_ca);
    split_band(ch, r_ch, i_ch);
    split_band(cv, r_cv, i_cv);
    split_band(cd, r_cd, i_cd);

    KEEL_TRY_ASSIGN(Idwt2Result re,
                    idwt2(MatRef<f64>(r_ca.as_ref(), rows, cols),
                          MatRef<f64>(r_ch.as_ref(), rows, cols),
                          MatRef<f64>(r_cv.as_ref(), rows, cols),
                          MatRef<f64>(r_cd.as_ref(), rows, cols),
                          lo_r, hi_r, target_rows, target_cols, mode, scratch.allocator()));
    KEEL_TRY_ASSIGN(Idwt2Result im,
                    idwt2(MatRef<f64>(i_ca.as_ref(), rows, cols),
                          MatRef<f64>(i_ch.as_ref(), rows, cols),
                          MatRef<f64>(i_cv.as_ref(), rows, cols),
                          MatRef<f64>(i_cd.as_ref(), rows, cols),
                          lo_r, hi_r, target_rows, target_cols, mode, scratch.allocator()));

    const usize total = re.out.size();
    Mat2DResult<c64> out(alloc);
    out.rows = re.rows;
    out.cols = re.cols;
    out.data.resize(total);
    for (usize i = 0u; i < total; ++i) {
        out.data[i] = c64(re.out[i], im.out[i]);
    }
    return out;
}

} // namespace stem::wavelet
