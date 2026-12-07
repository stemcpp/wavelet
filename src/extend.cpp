// stemcpp/wavelet/src/extend.cpp
// Pure zero-STL 1-D signal boundary extension (all 9 wavelet extension modes).

#include "stem/wavelet.h"

#include "keel/arena.h"

using namespace keel;

namespace stem::wavelet {

namespace {

[[nodiscard]] i64 floor_div(i64 a, i64 b) noexcept {
    i64 q = a / b;
    const i64 r = a % b;
    if (r != 0 && ((r < 0) != (b < 0))) {
        --q;
    }
    return q;
}

[[nodiscard]] i64 euclid_mod(i64 a, i64 b) noexcept {
    const i64 r = a % b;
    return (r < 0) ? (r + b) : r;
}

template <typename T>
Result<Array<T>> extend_1d_impl(ArrayRef<T> xv, i64 lf, ExtendSide side, ExtendMode mode,
                                Allocator* alloc) {
    if (xv.empty() || lf < 0) {
        return ErrorCode::InvalidArgument;
    }
    if (xv.size() > as<usize>(Limits<i64>::kMax / 2)) {
        return ErrorCode::Overflow;
    }
    const i64 n = as<i64>(xv.size());

    ArenaTemp scratch = get_scratch(alloc);
    Array<T> src(xv, scratch.allocator());
    if (mode == ExtendMode::Per && (n % 2) == 1) {
        src.push_back(xv[as<usize>(n - 1)]);
    }
    const ArrayRef<T> mid = (mode == ExtendMode::Per) ? src.as_ref() : xv;
    const i64 mlen = as<i64>(mid.size());

    const i64 left_n = (side == ExtendSide::Right) ? 0 : lf;
    const i64 right_n = (side == ExtendSide::Left) ? 0 : lf;
    const usize ul = as<usize>(left_n);
    const usize um = as<usize>(mlen);
    const usize ur = as<usize>(right_n);
    if (ul > Limits<usize>::kMax - um || ur > Limits<usize>::kMax - (ul + um)) {
        return ErrorCode::Overflow;
    }

    auto sample_at = [&](i64 idx) noexcept -> T {
        switch (mode) {
        case ExtendMode::Sym: {
            const i64 period = 2 * n;
            const i64 r = euclid_mod(idx, period);
            return (r < n) ? xv[as<usize>(r)] : xv[as<usize>(period - 1 - r)];
        }
        case ExtendMode::SymW: {
            if (n == 1) return xv[0];
            const i64 period = 2 * (n - 1);
            const i64 r = euclid_mod(idx, period);
            return (r < n) ? xv[as<usize>(r)] : xv[as<usize>(period - r)];
        }
        case ExtendMode::Asym: {
            if (n == 1) return xv[0];
            const i64 period = 2 * n;
            const i64 r = euclid_mod(idx, period);
            return (r < n) ? xv[as<usize>(r)] : -xv[as<usize>(period - 1 - r)];
        }
        case ExtendMode::AsymW: {
            if (n == 1) return xv[0];
            const i64 period = 2 * (n - 1);
            const i64 q = floor_div(idx, period);
            const i64 r = idx - q * period;
            const T base =
                (r < n) ? xv[as<usize>(r)] : (T(2) * xv[as<usize>(n - 1)] - xv[as<usize>(period - r)]);
            const T span = xv[as<usize>(n - 1)] - xv[0];
            return base + T(as<f64>(q) * 2.0) * span;
        }
        case ExtendMode::Sp0:
            return (idx < 0) ? xv[0] : xv[as<usize>(n - 1)];
        case ExtendMode::Sp1:
            if (idx < 0) {
                const T slope = (n >= 2) ? (xv[1] - xv[0]) : T(0);
                return xv[0] + T(as<f64>(idx)) * slope;
            } else {
                const T slope = (n >= 2) ? (xv[as<usize>(n - 1)] - xv[as<usize>(n - 2)]) : T(0);
                return xv[as<usize>(n - 1)] + T(as<f64>(idx - (n - 1))) * slope;
            }
        case ExtendMode::Per:
            return src[as<usize>(euclid_mod(idx, mlen))];
        case ExtendMode::Ppd:
            return xv[as<usize>(euclid_mod(idx, n))];
        case ExtendMode::Zpd:
            return T(0);
        }
        return T(0);
    };

    Array<T> out(alloc);
    out.reserve(ul + um + ur);
    for (i64 i = 0; i < left_n; ++i) {
        out.push_back(sample_at(i - left_n));
    }
    for (i64 i = 0; i < mlen; ++i) {
        out.push_back(mid[as<usize>(i)]);
    }
    for (i64 i = 0; i < right_n; ++i) {
        out.push_back(sample_at(mlen + i));
    }
    return out;
}

} // namespace

Result<Array<f64>> wextend_1d(ArrayRef<f64> x, i64 lf, ExtendSide side, ExtendMode mode,
                              Allocator* alloc) {
    return extend_1d_impl<f64>(x, lf, side, mode, alloc);
}

Result<Array<c64>> wextend_1d(ArrayRef<c64> x, i64 lf, ExtendSide side, ExtendMode mode,
                              Allocator* alloc) {
    return extend_1d_impl<c64>(x, lf, side, mode, alloc);
}

namespace {

template <typename T>
Result<Mat2DResult<T>> extend_2d_impl(MatRef<T> x, i64 lf_rows, i64 lf_cols, bool ext_rows,
                                      bool ext_cols, ExtendSide side_rows, ExtendSide side_cols,
                                      ExtendMode mode, Allocator* alloc) {
    usize rows = x.rows();
    usize cols = x.cols();
    if (lf_rows < 0 || lf_cols < 0) return ErrorCode::InvalidArgument;

    ArenaTemp scratch = keel::get_scratch(alloc);
    Array<T> cur(rows * cols, T{}, scratch.allocator());
    const T* src = x.data();
    for (usize i = 0u; i < rows * cols; ++i) cur[i] = src[i];

    if (ext_rows && lf_rows > 0 && cols > 0u) {
        usize new_rows = rows;
        Array<T> next_mat(scratch.allocator());
        for (usize c = 0u; c < cols; ++c) {
            KEEL_TRY_ASSIGN(Array<T> col_ext,
                            extend_1d_impl<T>(ArrayRef<T>(cur.data() + c * rows, rows), lf_rows,
                                              side_rows, mode, scratch.allocator()));
            if (c == 0u) {
                new_rows = col_ext.size();
                next_mat.assign(new_rows * cols, T{});
            }
            for (usize r = 0u; r < new_rows; ++r) {
                next_mat[c * new_rows + r] = col_ext[r];
            }
        }
        cur = keel::move(next_mat);
        rows = new_rows;
    }

    if (ext_cols && lf_cols > 0 && rows > 0u) {
        Array<T> row_in(cols, T{}, scratch.allocator());
        usize new_cols = cols;
        Array<T> next_mat(scratch.allocator());
        for (usize r = 0u; r < rows; ++r) {
            for (usize c = 0u; c < cols; ++c) row_in[c] = cur[c * rows + r];
            KEEL_TRY_ASSIGN(Array<T> row_ext,
                            extend_1d_impl<T>(row_in.as_ref(), lf_cols, side_cols, mode,
                                              scratch.allocator()));
            if (r == 0u) {
                new_cols = row_ext.size();
                next_mat.assign(rows * new_cols, T{});
            }
            for (usize c = 0u; c < new_cols; ++c) {
                next_mat[c * rows + r] = row_ext[c];
            }
        }
        cur = keel::move(next_mat);
        cols = new_cols;
    }

    Array<T> out(rows * cols, T{}, alloc);
    for (usize i = 0u; i < rows * cols; ++i) out[i] = cur[i];
    return Mat2DResult<T>{keel::move(out), rows, cols};
}

} // namespace

Result<Mat2DResult<f64>> wextend_2d(MatRef<f64> x, i64 lf_rows, i64 lf_cols, bool ext_rows,
                                    bool ext_cols, ExtendSide side_rows, ExtendSide side_cols,
                                    ExtendMode mode, Allocator* alloc) {
    return extend_2d_impl<f64>(x, lf_rows, lf_cols, ext_rows, ext_cols, side_rows, side_cols, mode,
                               alloc);
}

Result<Mat2DResult<c64>> wextend_2d(MatRef<c64> x, i64 lf_rows, i64 lf_cols, bool ext_rows,
                                    bool ext_cols, ExtendSide side_rows, ExtendSide side_cols,
                                    ExtendMode mode, Allocator* alloc) {
    return extend_2d_impl<c64>(x, lf_rows, lf_cols, ext_rows, ext_cols, side_rows, side_cols, mode,
                               alloc);
}

} // namespace stem::wavelet
