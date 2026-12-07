#pragma once

#include "keel/array.h"
#include "keel/complex.h"
#include "keel/core.h"
#include "keel/error.h"
#include "keel/math.h"
#include "keel/md_ref.h"
#include "keel/memory.h"
#include "keel/ref.h"
#include "keel/result.h"
#include "keel/string.h"

namespace stem::wavelet {

using keel::Allocator;
using keel::Array;
using keel::ArrayRef;
using keel::c64;
using keel::Error;
using keel::f64;
using keel::i32;
using keel::i64;
using keel::MatRef;
using keel::MutArrayRef;
using keel::MutMatRef;
using keel::Result;
using keel::StringRef;
using keel::u8;
using keel::usize;

// ============================================================================
// Filter Banks (haar, db1..db10, sym2..sym10, coif1..coif5, bior*, rbio*)
// ============================================================================

struct FilterBank {
    Array<f64> lo_d; ///< Analysis (decomposition) low-pass filter
    Array<f64> hi_d; ///< Analysis (decomposition) high-pass filter
    Array<f64> lo_r; ///< Synthesis (reconstruction) low-pass filter
    Array<f64> hi_r; ///< Synthesis (reconstruction) high-pass filter

    FilterBank() noexcept = default;
    explicit FilterBank(Allocator* alloc) noexcept
        : lo_d(alloc), hi_d(alloc), lo_r(alloc), hi_r(alloc) {}
};

/// Look up a built-in orthogonal or biorthogonal wavelet filter bank by name.
[[nodiscard]] Result<FilterBank> lookup_filters(StringRef name, Allocator* alloc = nullptr);

/// Construct an orthogonal filter quadruple [Lo_D, Hi_D, Lo_R, Hi_R] from a
/// non-empty scaling filter `scaling_w` with finite non-zero sum.
[[nodiscard]] Result<FilterBank> orthfilt(ArrayRef<f64> scaling_w, Allocator* alloc = nullptr);

/// Quadrature mirror filter: `out[k] = (-1)^(k + parity) * x[N - 1 - k]`.
/// Supports in-place aliasing (`out` == `x`).
[[nodiscard]] Error qmf(ArrayRef<f64> x, MutArrayRef<f64> out) noexcept;
[[nodiscard]] Error qmf(ArrayRef<f64> x, i32 parity, MutArrayRef<f64> out) noexcept;

// ============================================================================
// 1D Single-Level & Multilevel DWT (symmetric boundary extension)
// ============================================================================

struct Dwt1Result {
    Array<f64> ca; ///< Approximation coefficients
    Array<f64> cd; ///< Detail coefficients

    Dwt1Result() noexcept = default;
    explicit Dwt1Result(Allocator* alloc) noexcept : ca(alloc), cd(alloc) {}
    Dwt1Result(Array<f64> ca_in, Array<f64> cd_in) noexcept
        : ca(keel::move(ca_in)), cd(keel::move(cd_in)) {}
};

[[nodiscard]] Result<Dwt1Result> dwt(ArrayRef<f64> x, ArrayRef<f64> lo_d, ArrayRef<f64> hi_d,
                                     Allocator* alloc = nullptr);

[[nodiscard]] Result<Array<f64>> idwt(ArrayRef<f64> ca, ArrayRef<f64> cd, ArrayRef<f64> lo_r,
                                      ArrayRef<f64> hi_r, i64 target_len = -1,
                                      Allocator* alloc = nullptr);

struct Wavedec1Result {
    Array<f64> c;   ///< Packed [cA_n, cD_n, cD_{n-1}, ..., cD_1]
    Array<usize> l; ///< Bookkeeping lengths [|cA_n|, |cD_n|, ..., |cD_1|, |x|]

    Wavedec1Result() noexcept = default;
    explicit Wavedec1Result(Allocator* alloc) noexcept : c(alloc), l(alloc) {}
};

[[nodiscard]] Result<Wavedec1Result> wavedec(ArrayRef<f64> x, i32 level, const FilterBank& fb,
                                             Allocator* alloc = nullptr);

[[nodiscard]] Result<Array<f64>> waverec(ArrayRef<f64> c, ArrayRef<usize> l, const FilterBank& fb,
                                         Allocator* alloc = nullptr);

[[nodiscard]] Result<Array<f64>> appcoef(ArrayRef<f64> c, ArrayRef<usize> l, ArrayRef<f64> lo_r,
                                         ArrayRef<f64> hi_r, i32 level = -1,
                                         Allocator* alloc = nullptr);

/// Extract 0-based detail subband `level` (`0 .. n_max - 1`, where `0` is finest detail `cD_1`
/// and `n_max - 1` is coarsest detail `cD_N`).
[[nodiscard]] Result<Array<f64>> detcoef(ArrayRef<f64> c, ArrayRef<usize> l, i32 level,
                                         Allocator* alloc = nullptr);

// ============================================================================
// 2D Separable DWT / IDWT (column-major matrices)
// ============================================================================

struct Dwt2Result {
    Array<f64> ca; ///< LL (rows x cols, column-major)
    Array<f64> ch; ///< LH horizontal detail
    Array<f64> cv; ///< HL vertical detail
    Array<f64> cd; ///< HH diagonal detail
    usize rows = 0;
    usize cols = 0;

    Dwt2Result() noexcept = default;
    explicit Dwt2Result(Allocator* alloc) noexcept
        : ca(alloc), ch(alloc), cv(alloc), cd(alloc) {}

    [[nodiscard]] MatRef<f64> ca_view() const noexcept KEEL_LIFETIMEBOUND { return MatRef<f64>(ca.as_ref(), rows, cols); }
    [[nodiscard]] MatRef<f64> ch_view() const noexcept KEEL_LIFETIMEBOUND { return MatRef<f64>(ch.as_ref(), rows, cols); }
    [[nodiscard]] MatRef<f64> cv_view() const noexcept KEEL_LIFETIMEBOUND { return MatRef<f64>(cv.as_ref(), rows, cols); }
    [[nodiscard]] MatRef<f64> cd_view() const noexcept KEEL_LIFETIMEBOUND { return MatRef<f64>(cd.as_ref(), rows, cols); }
};

[[nodiscard]] Result<Dwt2Result> dwt2(MatRef<f64> x, const FilterBank& fb,
                                      Allocator* alloc = nullptr);

struct Idwt2Result {
    Array<f64> out; ///< Column-major matrix (rows x cols)
    usize rows = 0;
    usize cols = 0;

    Idwt2Result() noexcept = default;
    explicit Idwt2Result(Allocator* alloc) noexcept : out(alloc) {}
    Idwt2Result(Array<f64> out_in, usize rows_in, usize cols_in) noexcept
        : out(keel::move(out_in)), rows(rows_in), cols(cols_in) {}

    [[nodiscard]] MatRef<f64> view() const noexcept KEEL_LIFETIMEBOUND { return MatRef<f64>(out.as_ref(), rows, cols); }
};

[[nodiscard]] Result<Idwt2Result> idwt2(MatRef<f64> ca, MatRef<f64> ch, MatRef<f64> cv,
                                        MatRef<f64> cd, const FilterBank& fb,
                                        i64 target_rows = -1, i64 target_cols = -1,
                                        Allocator* alloc = nullptr);

// ============================================================================
// Undecimated Transforms: SWT & MODWT (column-major)
// ============================================================================

struct SwtResult {
    Array<f64> swa; ///< Approximations (levels x length, column-major)
    Array<f64> swd; ///< Details (levels x length, column-major)
    usize levels = 0;
    usize length = 0;

    SwtResult() noexcept = default;
    explicit SwtResult(Allocator* alloc) noexcept : swa(alloc), swd(alloc) {}

    [[nodiscard]] MatRef<f64> swa_view() const noexcept KEEL_LIFETIMEBOUND {
        return MatRef<f64>(swa.as_ref(), levels, length);
    }
    [[nodiscard]] MatRef<f64> swd_view() const noexcept KEEL_LIFETIMEBOUND {
        return MatRef<f64>(swd.as_ref(), levels, length);
    }
};

/// Stationary (a trous) wavelet transform. Signal length must be divisible by 2^level.
[[nodiscard]] Result<SwtResult> swt_ad(ArrayRef<f64> x, i32 level, ArrayRef<f64> lo_d,
                                       ArrayRef<f64> hi_d, Allocator* alloc = nullptr);

/// Single-phase inverse SWT reconstruction kernel (`out.size() == ae.size() + ao.size()`).
/// Reconstructs one coarsest->finest phase from even `(ae, de)` and odd `(ao, doo)` sub-phases.
[[nodiscard]] Error iswt_phase_step(ArrayRef<f64> ae, ArrayRef<f64> de, ArrayRef<f64> ao,
                                    ArrayRef<f64> doo, ArrayRef<f64> lo_r, ArrayRef<f64> hi_r,
                                    MutArrayRef<f64> out, Allocator* alloc = nullptr);

struct ModwtResult {
    Array<f64> w; ///< Column-major ((levels + 1) x length)
    usize levels = 0;
    usize length = 0;

    ModwtResult() noexcept = default;
    explicit ModwtResult(Allocator* alloc) noexcept : w(alloc) {}

    [[nodiscard]] MatRef<f64> view() const noexcept KEEL_LIFETIMEBOUND {
        return MatRef<f64>(w.as_ref(), levels + 1, length);
    }
};

/// Maximal-overlap DWT (MODWT), column-major `(level + 1) x N`:
/// rows `0..level-1` = wavelet bands `W_1..W_level`, row `level` = scaling band `V_level`.
[[nodiscard]] Result<ModwtResult> modwt(ArrayRef<f64> x, i32 level, const FilterBank& fb,
                                        Allocator* alloc = nullptr);

/// Inverse MODWT from column-major `(levels + 1) x N` matrix `w`.
[[nodiscard]] Result<Array<f64>> imodwt(MatRef<f64> w, const FilterBank& fb,
                                        Allocator* alloc = nullptr);

// ============================================================================
// Thresholding, Noise Estimation, Denoising & Entropy
// ============================================================================

[[nodiscard]] Error threshold_soft(ArrayRef<f64> x, f64 t, MutArrayRef<f64> out) noexcept;
[[nodiscard]] Error threshold_hard(ArrayRef<f64> x, f64 t, MutArrayRef<f64> out) noexcept;

/// Robust noise standard deviation estimate: median(|detail|) / 0.6745.
[[nodiscard]] Result<f64> noise_sigma_mad(ArrayRef<f64> detail, Allocator* alloc = nullptr);

/// Universal-threshold (VisuShrink) soft-thresholding 1D wavelet denoiser.
[[nodiscard]] Result<Array<f64>> denoise_visushrink(ArrayRef<f64> x, i32 level,
                                                    const FilterBank& fb,
                                                    Allocator* alloc = nullptr);

enum class EntropyKind : u8 {
    Shannon = 0,
    LogEnergy,
    Threshold,
    Sure,
    Norm,
};

[[nodiscard]] f64 entropy(ArrayRef<f64> x, EntropyKind kind, f64 param = 0.0) noexcept;

// ============================================================================
// Multilevel 1D/2D Utilities, Haar & Dyadic Primitives
// ============================================================================

/// Energy percentages for a 1D `wavedec` decomposition `(c, l)`.
/// Returns approximation percentage `ea` and writes finest-first detail percentages
/// `ed_out[0..n_levels-1]` (detail level 0 .. n_levels - 1).
[[nodiscard]] Result<f64> wenergy(ArrayRef<f64> c, ArrayRef<usize> l,
                                  MutArrayRef<f64> ed_out) noexcept;

/// Direct upsampling and synthesis filtering (`is_detail == false` for approximation, `true` for detail).
[[nodiscard]] Result<Array<f64>> upcoef(ArrayRef<f64> x, const FilterBank& fb, bool is_detail,
                                        i32 level, i64 target_len = -1,
                                        Allocator* alloc = nullptr);

/// Single-branch 1D reconstruction from a `wavedec` `(c, l)` decomposition.
/// For `is_detail == false`, `level` is in `0 .. n_max` (`-1` selects coarsest `n_max`).
/// For `is_detail == true`, `level` is 0-based in `0 .. n_max - 1` (`0` = finest detail `cD_1`,
/// `-1` selects coarsest detail `n_max - 1`).
[[nodiscard]] Result<Array<f64>> wrcoef(ArrayRef<f64> c, ArrayRef<usize> l, ArrayRef<f64> lo_r,
                                        ArrayRef<f64> hi_r, bool is_detail, i32 level = -1,
                                        Allocator* alloc = nullptr);

/// Maximum useful wavelet decomposition level for a signal of length `signal_len` and filter length `filter_len`.
[[nodiscard]] usize wmaxlev(usize signal_len, usize filter_len) noexcept;

enum class Detail2D : u8 {
    Horizontal = 0,
    Vertical,
    Diagonal,
};

struct Wavedec2Result {
    Array<f64> c;        ///< Packed [cA_N | cH_N cV_N cD_N | ... | cH_1 cV_1 cD_1]
    Array<usize> s_rows; ///< Bookkeeping row sizes (N + 2 entries)
    Array<usize> s_cols; ///< Bookkeeping col sizes (N + 2 entries)

    Wavedec2Result() noexcept = default;
    explicit Wavedec2Result(Allocator* alloc) noexcept
        : c(alloc), s_rows(alloc), s_cols(alloc) {}
};

[[nodiscard]] Result<Wavedec2Result> wavedec2(MatRef<f64> x, i32 level, const FilterBank& fb,
                                              Allocator* alloc = nullptr);

[[nodiscard]] Result<Idwt2Result> appcoef2(ArrayRef<f64> c, ArrayRef<usize> s_rows,
                                           ArrayRef<usize> s_cols, const FilterBank& fb,
                                           i32 level = -1, Allocator* alloc = nullptr);

[[nodiscard]] Result<Idwt2Result> waverec2(ArrayRef<f64> c, ArrayRef<usize> s_rows,
                                           ArrayRef<usize> s_cols, const FilterBank& fb,
                                           Allocator* alloc = nullptr);

/// Extract 2D 0-based detail subband `level` (`0 .. n_max - 1`, where `0` is finest detail `cD_1`
/// and `n_max - 1` is coarsest detail `cD_N`).
[[nodiscard]] Result<Idwt2Result> detcoef2(ArrayRef<f64> c, ArrayRef<usize> s_rows,
                                           ArrayRef<usize> s_cols, Detail2D kind, i32 level,
                                           Allocator* alloc = nullptr);

/// Largest k such that 2^k divides `n`.
[[nodiscard]] i32 haar_max_level(usize n) noexcept;

/// Single-level 1D Haar decomposition (orthogonal or lifting integer mode).
/// Requires `x.size()` even, `a_out.size() >= x.size()/2`, `d_out.size() >= x.size()/2`.
[[nodiscard]] Error haar_step(ArrayRef<f64> x, MutArrayRef<f64> a_out,
                              MutArrayRef<f64> d_out) noexcept;
[[nodiscard]] Error haar_step(ArrayRef<f64> x, bool integer_lifting, MutArrayRef<f64> a_out,
                              MutArrayRef<f64> d_out) noexcept;
[[nodiscard]] Error haar_step(ArrayRef<c64> x, MutArrayRef<c64> a_out,
                              MutArrayRef<c64> d_out) noexcept;

/// Single-level 1D inverse Haar reconstruction (orthogonal or lifting integer mode).
/// Requires `a.size() == d.size()` and `x_out.size() >= 2 * a.size()`.
[[nodiscard]] Error ihaar_step(ArrayRef<f64> a, ArrayRef<f64> d,
                               MutArrayRef<f64> x_out) noexcept;
[[nodiscard]] Error ihaar_step(ArrayRef<f64> a, ArrayRef<f64> d, bool integer_lifting,
                               MutArrayRef<f64> x_out) noexcept;
[[nodiscard]] Error ihaar_step(ArrayRef<c64> a, ArrayRef<c64> d,
                               MutArrayRef<c64> x_out) noexcept;

/// 1D dyadic downsampling (`keep_odd == false` keeps 0-based indices 1,3,...; `true` keeps 0,2,...).
[[nodiscard]] Error dyaddown_1d(ArrayRef<f64> x, MutArrayRef<f64> out) noexcept;
[[nodiscard]] Error dyaddown_1d(ArrayRef<f64> x, bool keep_odd, MutArrayRef<f64> out) noexcept;

/// 1D dyadic upsampling (`pad_ends == false` -> length `2*N-1`; `true` -> length `2*N+1` with leading/trailing 0).
[[nodiscard]] Error dyadup_1d(ArrayRef<f64> x, MutArrayRef<f64> out) noexcept;
[[nodiscard]] Error dyadup_1d(ArrayRef<f64> x, bool pad_ends, MutArrayRef<f64> out) noexcept;

enum class DyadAxis : u8 {
    Cols = 0,
    Rows = 1,
    Both = 2,
};

[[nodiscard]] Error dyaddown_2d(MatRef<f64> x, bool keep_odd, DyadAxis axis,
                                MutMatRef<f64> out) noexcept;
[[nodiscard]] Error dyadup_2d(MatRef<f64> x, bool pad_ends, DyadAxis axis,
                              MutMatRef<f64> out) noexcept;

// ============================================================================
// Continuous Wavelet Shapes, Center Frequency & Continuous Wavelet Transform
// ============================================================================

[[nodiscard]] Error mexihat(f64 lb, f64 ub, MutArrayRef<f64> psi, MutArrayRef<f64> x) noexcept;
[[nodiscard]] Error morlet(f64 lb, f64 ub, MutArrayRef<f64> psi, MutArrayRef<f64> x) noexcept;
[[nodiscard]] f64 meyeraux(f64 v) noexcept;
[[nodiscard]] Error meyeraux(ArrayRef<f64> in, MutArrayRef<f64> out) noexcept;
[[nodiscard]] Error shanwavf(f64 lb, f64 ub, f64 fb, f64 fc, MutArrayRef<c64> psi,
                             MutArrayRef<f64> x) noexcept;
[[nodiscard]] Error cmorwavf(f64 lb, f64 ub, f64 fb, f64 fc, MutArrayRef<c64> psi,
                             MutArrayRef<f64> x) noexcept;
[[nodiscard]] Error fbspwavf(f64 lb, f64 ub, i32 m, f64 fb, f64 fc, MutArrayRef<c64> psi,
                             MutArrayRef<f64> x) noexcept;
[[nodiscard]] Error gauswavf(f64 lb, f64 ub, i32 p, MutArrayRef<f64> psi,
                             MutArrayRef<f64> x) noexcept;
[[nodiscard]] Error cgauwavf(f64 lb, f64 ub, i32 p, MutArrayRef<c64> psi, MutArrayRef<f64> x,
                             Allocator* alloc = nullptr);

struct WavefunPsiResult {
    Array<f64> psi_real;
    Array<c64> psi_cplx;
    Array<f64> xval;
    bool is_complex = false;

    WavefunPsiResult() noexcept = default;
    explicit WavefunPsiResult(Allocator* alloc) noexcept
        : psi_real(alloc), psi_cplx(alloc), xval(alloc) {}
};

[[nodiscard]] Result<WavefunPsiResult> wavefun_psi(StringRef name, i32 iter = 8,
                                                   Allocator* alloc = nullptr);

struct CentfrqResult {
    f64 freq = 0.0;
    Array<f64> xval;
    Array<f64> recfreq_real;
    Array<c64> recfreq_cplx;
    bool is_complex = false;

    CentfrqResult() noexcept = default;
    explicit CentfrqResult(Allocator* alloc) noexcept
        : xval(alloc), recfreq_real(alloc), recfreq_cplx(alloc) {}
};

[[nodiscard]] Result<CentfrqResult> centfrq(StringRef name, i32 iter = 8, bool with_recfreq = false,
                                            Allocator* alloc = nullptr);

enum class CwtWavelet : u8 {
    Morse = 0,
    Amor,
    Bump,
};

struct CwtOptions {
    CwtWavelet wavelet = CwtWavelet::Morse;
    i32 voices_per_octave = 10;
    f64 time_bandwidth = 60.0;
    f64 gamma = 3.0;
    bool extend_signal = true;
    f64 fmin = 0.0;
    f64 fmax = 0.0;
};

struct CwtResult {
    Array<c64> cfs;   ///< Complex CWT coefficients (num_scales x num_samples, column-major)
    Array<f64> freqs; ///< Scale frequencies in Hz (length num_scales)
    Array<f64> coi;   ///< Cone of influence frequencies in Hz (length num_samples)
    usize num_scales = 0;
    usize num_samples = 0;

    CwtResult() noexcept = default;
    explicit CwtResult(Allocator* alloc) noexcept : cfs(alloc), freqs(alloc), coi(alloc) {}

    [[nodiscard]] MatRef<c64> cfs_view() const noexcept KEEL_LIFETIMEBOUND {
        return MatRef<c64>(cfs.as_ref(), num_scales, num_samples);
    }
};

/// 1D analytic Continuous Wavelet Transform (Morse, Analytic Morlet, or Bump).
/// Set `opts.fmin > 0 && opts.fmax > opts.fmin` to restrict frequency limits; leave `0.0` for automatic range.
[[nodiscard]] Result<CwtResult> cwt(ArrayRef<f64> x, f64 sample_rate,
                                    const CwtOptions& opts = {}, Allocator* alloc = nullptr);

// ============================================================================
// 1-D Signal Boundary Extension (wextend)
// ============================================================================

enum class ExtendMode : u8 {
    Sym = 0, // half-point symmetric ('sym', 'symh')
    SymW,    // whole-point symmetric ('symw')
    Asym,    // half-point antisymmetric ('asym', 'asymh')
    AsymW,   // whole-point antisymmetric ('asymw')
    Sp0,     // order-0 spline (edge replication)
    Sp1,     // order-1 spline (linear extrapolation: 'sp1', 'spd')
    Per,     // periodic with edge-pad on odd length ('per')
    Zpd,     // zero padding ('zpd')
    Ppd,     // pure periodic ('ppd')
};

enum class ExtendSide : u8 {
    Both = 0,
    Left,
    Right,
};

[[nodiscard]] Result<Array<f64>> wextend_1d(ArrayRef<f64> x, i64 lf, ExtendSide side,
                                            ExtendMode mode, Allocator* alloc = nullptr);
[[nodiscard]] Result<Array<c64>> wextend_1d(ArrayRef<c64> x, i64 lf, ExtendSide side,
                                            ExtendMode mode, Allocator* alloc = nullptr);

template <typename T>
struct Mat2DResult {
    Array<T> data; // rows x cols column-major
    usize rows = 0;
    usize cols = 0;

    Mat2DResult() noexcept = default;
    explicit Mat2DResult(Allocator* alloc) noexcept : data(alloc) {}
    Mat2DResult(Array<T> data_in, usize r_in, usize c_in) noexcept
        : data(keel::move(data_in)), rows(r_in), cols(c_in) {}
};

[[nodiscard]] Result<Mat2DResult<f64>> wextend_2d(MatRef<f64> x, i64 lf_rows, i64 lf_cols,
                                                  bool ext_rows, bool ext_cols,
                                                  ExtendSide side_rows, ExtendSide side_cols,
                                                  ExtendMode mode, Allocator* alloc = nullptr);
[[nodiscard]] Result<Mat2DResult<c64>> wextend_2d(MatRef<c64> x, i64 lf_rows, i64 lf_cols,
                                                  bool ext_rows, bool ext_cols,
                                                  ExtendSide side_rows, ExtendSide side_cols,
                                                  ExtendMode mode, Allocator* alloc = nullptr);

template <typename T>
inline void wkeep_2d_submatrix(MatRef<T> x, usize first_row, usize first_col,
                               MutMatRef<T> out) noexcept {
    const usize in_rows = x.rows();
    const usize out_rows = out.rows();
    const usize out_cols = out.cols();
    const T* src = x.data();
    T* dst = out.data();
    for (usize c = 0u; c < out_cols; ++c) {
        const usize sc = first_col + c;
        for (usize r = 0u; r < out_rows; ++r) {
            dst[c * out_rows + r] = src[sc * in_rows + first_row + r];
        }
    }
}

} // namespace stem::wavelet
