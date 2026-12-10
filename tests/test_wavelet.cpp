#include <keel/format.h>
#include <keel/fs.h>
#include <keel/math.h>
#include <stem/wavelet.h>

namespace {

keel::i32 g_failures = 0;

void check(bool cond, const char* msg) {
    if (!cond) {
        keel::eprintln("FAIL: %s", msg);
        ++g_failures;
    }
}

void check_near(keel::f64 got, keel::f64 expected, keel::f64 tol, const char* msg) {
    if (keel::abs(got - expected) > tol || keel::is_nan(got)) {
        keel::eprintln("FAIL: %s (got %.15g, expected %.15g, tol %.15g)", msg, got, expected, tol);
        ++g_failures;
    }
}

constexpr const char* kAll55Wavelets[] = {
    "haar",    "db1",     "db2",     "db3",     "db4",     "db5",     "db6",     "db7",     "db8",     "db9",
    "db10",    "sym2",    "sym3",    "sym4",    "sym5",    "sym6",    "sym7",    "sym8",    "sym9",    "sym10",
    "coif1",   "coif2",   "coif3",   "coif4",   "coif5",   "bior1.1", "bior1.3", "bior1.5", "bior2.2", "bior2.4",
    "bior2.6", "bior2.8", "bior3.1", "bior3.3", "bior3.5", "bior3.7", "bior3.9", "bior4.4", "bior5.5", "bior6.8",
    "rbio1.1", "rbio1.3", "rbio1.5", "rbio2.2", "rbio2.4", "rbio2.6", "rbio2.8", "rbio3.1", "rbio3.3", "rbio3.5",
    "rbio3.7", "rbio3.9", "rbio4.4", "rbio5.5", "rbio6.8",
};

void test_filters_and_dwt_roundtrip() {
    keel::f64 sig16[16];
    for (keel::usize i = 0; i < 16; ++i) {
        sig16[i] = keel::sin(0.3 * keel::as<keel::f64>(i)) + 0.5 * keel::cos(0.7 * keel::as<keel::f64>(i));
    }
    const keel::f64 sig15[15] = {1.2, -0.5, 3.1, 0.0, -2.4, 1.7, 0.9, -1.1, 2.2, 0.3, -0.8, 1.5, -2.0, 0.4, 1.9};
    const keel::f64 sig3[3] = {1.0, 2.0, 3.0};
    const keel::f64 sig1[1] = {4.25};

    // All 55 built-in filter banks: roundtrip on even (16), odd (15), short (3 < lf), and length-1 signals.
    for (const char* name : kAll55Wavelets) {
        const bool is_coif5 = (keel::StringRef(name) == "coif5");
        const keel::f64 tol1 = is_coif5 ? 1e-8 : 5e-10;
        const keel::f64 tol3 = is_coif5 ? 5e-8 : 1e-9;

        auto fb_res = stem::wavelet::lookup_filters(name);
        check(fb_res.is_ok(), name);
        const stem::wavelet::FilterBank& fb = fb_res.value();
        check(!fb.lo_d.empty() && fb.lo_d.size() == fb.hi_d.size() && fb.lo_d.size() == fb.lo_r.size() &&
                  fb.lo_d.size() == fb.hi_r.size(),
              "filter bank sizes match");

        // 16-sample 1-level and 3-level roundtrip
        auto d1 = stem::wavelet::dwt(sig16, fb.lo_d, fb.hi_d);
        check(d1.is_ok(), "dwt16 ok");
        auto rec = stem::wavelet::idwt(d1.value().ca, d1.value().cd, fb.lo_r, fb.hi_r, 16);
        check(rec.is_ok() && rec.value().size() == 16, "idwt16 length");
        for (keel::usize i = 0; i < 16; ++i) {
            check_near(rec.value()[i], sig16[i], tol1, "dwt/idwt16 roundtrip");
        }

        auto dec = stem::wavelet::wavedec(sig16, 3, fb);
        check(dec.is_ok(), "wavedec16 ok");
        auto wrec = stem::wavelet::waverec(dec.value().c, dec.value().l, fb);
        check(wrec.is_ok() && wrec.value().size() == 16, "waverec16 length");
        for (keel::usize i = 0; i < 16; ++i) {
            check_near(wrec.value()[i], sig16[i], tol3, "wavedec/waverec16 roundtrip");
        }

        // Odd 15-sample roundtrip
        auto d15 = stem::wavelet::dwt(sig15, fb.lo_d, fb.hi_d);
        check(d15.is_ok(), "dwt15 ok");
        auto r15 = stem::wavelet::idwt(d15.value().ca, d15.value().cd, fb.lo_r, fb.hi_r, 15);
        check(r15.is_ok() && r15.value().size() == 15, "idwt15 length");
        for (keel::usize i = 0; i < 15; ++i) {
            check_near(r15.value()[i], sig15[i], tol1, "dwt/idwt15 odd roundtrip");
        }

        // Short signal (n=3 < lf for most wavelets) roundtrip
        auto d3 = stem::wavelet::dwt(sig3, fb.lo_d, fb.hi_d);
        check(d3.is_ok(), "dwt3 ok");
        auto r3 = stem::wavelet::idwt(d3.value().ca, d3.value().cd, fb.lo_r, fb.hi_r, 3);
        check(r3.is_ok() && r3.value().size() == 3, "idwt3 length");
        for (keel::usize i = 0; i < 3; ++i) {
            check_near(r3.value()[i], sig3[i], tol1, "dwt/idwt3 short roundtrip");
        }

        // Length-1 signal roundtrip
        auto d_one = stem::wavelet::dwt(sig1, fb.lo_d, fb.hi_d);
        check(d_one.is_ok(), "dwt1 ok");
        auto r_one = stem::wavelet::idwt(d_one.value().ca, d_one.value().cd, fb.lo_r, fb.hi_r, 1);
        check(r_one.is_ok() && r_one.value().size() == 1, "idwt1 length");
        check_near(r_one.value()[0], sig1[0], tol1, "dwt/idwt1 roundtrip");
    }

    // Unknown filter lookup
    check(stem::wavelet::lookup_filters("nonexistent").error().code == keel::ErrorCode::NotFound,
          "unknown filter not found");
    check(stem::wavelet::lookup_filters("").error().code == keel::ErrorCode::InvalidArgument,
          "empty filter invalid");

    // orthfilt + qmf (including in-place aliasing & negative/extreme parity)
    const keel::f64 w_haar[2] = {0.5, 0.5};
    auto ofb_res = stem::wavelet::orthfilt(w_haar);
    check(ofb_res.is_ok(), "orthfilt ok");
    const auto& ofb = ofb_res.value();
    check(ofb.lo_r.size() == 2, "orthfilt size");
    check_near(ofb.lo_r[0], keel::kInvSqrt2, 1e-15, "orthfilt lo_r[0]");
    check_near(ofb.hi_d[0], -keel::kInvSqrt2, 1e-15, "orthfilt hi_d[0]");
    check_near(ofb.hi_d[1], keel::kInvSqrt2, 1e-15, "orthfilt hi_d[1]");

    keel::f64 q_even[4] = {1.0, 2.0, 3.0, 4.0};
    check(stem::wavelet::qmf(q_even, q_even).is_ok(), "qmf inplace even"); // in-place aliasing!
    check_near(q_even[0], 4.0, 1e-15, "qmf inplace even p=0 [0]");
    check_near(q_even[1], -3.0, 1e-15, "qmf inplace even p=0 [1]");
    check_near(q_even[2], 2.0, 1e-15, "qmf inplace even p=0 [2]");
    check_near(q_even[3], -1.0, 1e-15, "qmf inplace even p=0 [3]");

    keel::f64 q_odd[5] = {1.0, 2.0, 3.0, 4.0, 5.0};
    check(stem::wavelet::qmf(q_odd, -1, q_odd).is_ok(), "qmf inplace odd");
    check_near(q_odd[0], -5.0, 1e-15, "qmf inplace odd p=-1 [0]");
    check_near(q_odd[1], 4.0, 1e-15, "qmf inplace odd p=-1 [1]");
    check_near(q_odd[2], -3.0, 1e-15, "qmf inplace odd p=-1 [2]");
    check_near(q_odd[3], 2.0, 1e-15, "qmf inplace odd p=-1 [3]");
    check_near(q_odd[4], -1.0, 1e-15, "qmf inplace odd p=-1 [4]");

    keel::f64 q_min[4] = {1.0, 2.0, 3.0, 4.0};
    check(stem::wavelet::qmf(q_min, keel::Limits<keel::i32>::kMin, q_min).is_ok(), "qmf kMin");
    check_near(q_min[0], 4.0, 1e-15, "qmf kMin parity [0]");
    check_near(q_min[1], -3.0, 1e-15, "qmf kMin parity [1]");

    // idwt single-branch (empty ca or empty cd) regression: default target length must use max(la, ld)
    auto db4_res = stem::wavelet::lookup_filters("db4");
    check(db4_res.is_ok(), "lookup db4");
    const auto& db4 = db4_res.value();
    auto d_s = stem::wavelet::dwt(sig16, db4.lo_d, db4.hi_d).value();
    auto rec_a = stem::wavelet::idwt(d_s.ca, keel::ArrayRef<keel::f64>{}, db4.lo_r, db4.hi_r);
    auto rec_d = stem::wavelet::idwt(keel::ArrayRef<keel::f64>{}, d_s.cd, db4.lo_r, db4.hi_r);
    check(rec_a.is_ok() && rec_d.is_ok() && rec_a.value().size() == 16 && rec_d.value().size() == 16,
          "idwt single-branch default length == 16");
    for (keel::usize i = 0; i < 16; ++i) {
        check_near(rec_a.value()[i] + rec_d.value()[i], sig16[i], 1e-11, "idwt(ca,[]) + idwt([],cd) == x");
    }
    auto rec_zero = stem::wavelet::idwt(d_s.ca, d_s.cd, db4.lo_r, db4.hi_r, 0);
    check(rec_zero.is_err(), "idwt target_len=0 rejected");

    // wavedec/appcoef/detcoef invalid inputs & overflow protection
    stem::wavelet::FilterBank empty_fb;
    check(stem::wavelet::wavedec(sig16, 2, empty_fb).is_err(), "wavedec invalid fb rejected");
    check(stem::wavelet::wavedec(keel::ArrayRef<keel::f64>{}, 2, db4).is_err(), "wavedec empty x rejected");

    const keel::usize bad_l[3] = {4, keel::Limits<keel::usize>::kMax, 8};
    check(stem::wavelet::detcoef(sig16, bad_l, 0).is_err(), "detcoef overflow l rejected");
    check(stem::wavelet::detcoef(sig16, bad_l, 1).is_err(), "detcoef out-of-range level rejected");
    check(stem::wavelet::appcoef(sig16, bad_l, db4.lo_r, db4.hi_r, 0).is_err(), "appcoef overflow l rejected");
    auto dec_ok = stem::wavelet::wavedec(sig16, 2, db4).value();
    check(stem::wavelet::appcoef(dec_ok.c, dec_ok.l, keel::ArrayRef<keel::f64>{}, db4.hi_r, 0).is_err(),
          "appcoef invalid filter rejected");
}

void test_dwt2_and_modwt_roundtrip() {
    const auto fb = stem::wavelet::lookup_filters("db2").value();

    keel::f64 img[6 * 8];
    for (keel::usize i = 0; i < 48; ++i) img[i] = keel::as<keel::f64>(i % 7) - 3.0;
    auto d2_res = stem::wavelet::dwt2(keel::MatRef<keel::f64>(img, 6, 8), fb);
    check(d2_res.is_ok(), "dwt2 ok");
    const auto& d2 = d2_res.value();
    auto r2_res =
        stem::wavelet::idwt2(d2.ca_view(), d2.ch_view(), d2.cv_view(), d2.cd_view(), fb, 6, 8);
    check(r2_res.is_ok(), "idwt2 ok");
    const auto& r2 = r2_res.value();
    check(r2.rows == 6 && r2.cols == 8, "idwt2 shape");
    for (keel::usize i = 0; i < 48; ++i) {
        check_near(r2.out[i], img[i], 1e-11, "dwt2/idwt2 roundtrip");
    }

    // Odd and short 2D dimensions (5x7 with db4)
    const auto db4 = stem::wavelet::lookup_filters("db4").value();
    keel::f64 img_odd[5 * 7];
    for (keel::usize i = 0; i < 35; ++i) img_odd[i] = keel::sin(0.5 * keel::as<keel::f64>(i));
    auto d2_odd = stem::wavelet::dwt2(keel::MatRef<keel::f64>(img_odd, 5, 7), db4).value();
    auto r2_odd = stem::wavelet::idwt2(d2_odd.ca_view(), d2_odd.ch_view(), d2_odd.cv_view(),
                                       d2_odd.cd_view(), db4, 5, 7)
                      .value();
    check(r2_odd.rows == 5 && r2_odd.cols == 7, "idwt2 odd shape");
    for (keel::usize i = 0; i < 35; ++i) {
        check_near(r2_odd.out[i], img_odd[i], 1e-10, "dwt2/idwt2 odd 5x7 db4 roundtrip");
    }

    auto r2_zero =
        stem::wavelet::idwt2(d2.ca_view(), d2.ch_view(), d2.cv_view(), d2.cd_view(), fb, 0, 8);
    check(r2_zero.is_err(), "idwt2 target_rows=0 rejected");

    // Overflow guard on rows * cols via MatRef
    auto d2_ovf =
        stem::wavelet::dwt2(keel::MatRef<keel::f64>(img, keel::Limits<keel::usize>::kMax, 2), fb);
    check(d2_ovf.is_err(), "dwt2 overflow guard");

    // MODWT roundtrip & energy conservation & high level (>= 64, no shift UB!)
    keel::f64 sig[13];
    for (keel::usize i = 0; i < 13; ++i) sig[i] = keel::cos(0.4 * keel::as<keel::f64>(i));
    auto w_res = stem::wavelet::modwt(sig, 3, fb);
    check(w_res.is_ok(), "modwt ok");
    const auto& w = w_res.value();
    auto irec_res = stem::wavelet::imodwt(w.view(), fb);
    check(irec_res.is_ok() && irec_res.value().size() == 13, "imodwt length");
    for (keel::usize i = 0; i < 13; ++i) {
        check_near(irec_res.value()[i], sig[i], 1e-11, "modwt/imodwt roundtrip");
    }

    // Energy conservation: ||W||_2^2 == ||x||_2^2
    keel::f64 ex = 0.0, ew = 0.0;
    for (keel::usize i = 0; i < 13; ++i) ex += sig[i] * sig[i];
    for (keel::usize i = 0; i < w.w.size(); ++i) ew += w.w[i] * w.w[i];
    check_near(ew, ex, 1e-10, "modwt energy conservation");

    // High level >= 64 regression (no shift UB)
    auto w70 = stem::wavelet::modwt(sig, 70, fb).value();
    check(w70.w.size() == 71 * 13, "modwt level 70 size");
    auto irec70 = stem::wavelet::imodwt(w70.view(), fb).value();
    check(irec70.size() == 13, "imodwt level 70 size");
    for (keel::usize i = 0; i < 13; ++i) {
        check_near(irec70[i], sig[i], 1e-9, "modwt/imodwt level 70 roundtrip");
    }

    // Mismatched filter sizes rejected in modwt/imodwt
    stem::wavelet::FilterBank mismatch_fb;
    mismatch_fb.lo_d.resize(4);
    mismatch_fb.hi_d.resize(2);
    check(stem::wavelet::modwt(sig, 2, mismatch_fb).is_err(), "modwt mismatched filters rejected");
    check(stem::wavelet::imodwt(w.view(), mismatch_fb).is_err(), "imodwt mismatched filters rejected");
}

void test_swt_denoise_entropy() {
    const auto fb = stem::wavelet::lookup_filters("haar").value();

    keel::f64 sig[16];
    for (keel::usize i = 0; i < 16; ++i) sig[i] = keel::as<keel::f64>(i);
    auto s_res = stem::wavelet::swt_ad(sig, 2, fb.lo_d, fb.hi_d);
    check(s_res.is_ok(), "swt_ad ok");
    const auto& s = s_res.value();
    check(s.levels == 2 && s.length == 16 && s.swa.size() == 32 && s.swd.size() == 32, "swt_ad dims");

    // Non-divisible length & level >= 64 regression
    check(stem::wavelet::swt_ad(keel::ArrayRef<keel::f64>(sig, 15), 2, fb.lo_d, fb.hi_d).is_err(),
          "swt_ad non-divisible rejected");
    check(stem::wavelet::swt_ad(sig, 64, fb.lo_d, fb.hi_d).is_err(), "swt_ad level=64 rejected");

    auto dn = stem::wavelet::denoise_visushrink(sig, 2, fb);
    check(dn.is_ok() && dn.value().size() == 16, "denoise length");
    stem::wavelet::FilterBank bad_fb;
    check(stem::wavelet::denoise_visushrink(sig, 2, bad_fb).is_err(), "denoise invalid fb rejected");

    const keel::f64 v[4] = {-2.0, -0.5, 0.5, 3.0};
    keel::f64 out[4];
    check(stem::wavelet::threshold_soft(v, 1.0, out).is_ok(), "threshold_soft ok");
    check_near(out[0], -1.0, 1e-15, "soft -2");
    check_near(out[1], 0.0, 1e-15, "soft -0.5");
    check_near(out[3], 2.0, 1e-15, "soft 3");

    // NaN propagation in threshold_soft, threshold_hard, noise_sigma_mad, and entropy
    const keel::f64 v_nan[3] = {2.0, keel::kNaN, -3.0};
    keel::f64 out_nan[3];
    check(stem::wavelet::threshold_soft(v_nan, 1.0, out_nan).is_ok(), "threshold_soft nan ok");
    check(keel::is_nan(out_nan[1]), "threshold_soft propagates NaN");
    check(stem::wavelet::threshold_hard(v_nan, 1.0, out_nan).is_ok(), "threshold_hard nan ok");
    check(keel::is_nan(out_nan[1]), "threshold_hard propagates NaN");
    check(stem::wavelet::threshold_hard(v, keel::kNaN, out).is_ok(), "threshold_hard nan t ok");
    check(keel::is_nan(out[0]), "threshold_hard NaN threshold");

    const keel::f64 zero_in[1] = {0.0};
    keel::f64 zero_out[1];
    check(stem::wavelet::threshold_soft(zero_in, -1.0, zero_out).is_ok(), "threshold_soft neg t");
    check_near(zero_out[0], 0.0, 1e-15, "threshold_soft(0, -1) == 0");

    check(stem::wavelet::noise_sigma_mad(keel::ArrayRef<keel::f64>{}).is_err(),
          "noise_sigma_mad empty rejected");
    check(stem::wavelet::noise_sigma_mad(v_nan).is_err(), "noise_sigma_mad NaN rejected");
    const keel::f64 huge_pair[2] = {1e308, 1e308};
    auto mad_huge = stem::wavelet::noise_sigma_mad(huge_pair);
    check(mad_huge.is_ok() && keel::is_finite(mad_huge.value()),
          "noise_sigma_mad no midpoint overflow");

    check_near(stem::wavelet::entropy(v, stem::wavelet::EntropyKind::Threshold, 1.0), 2.0, 1e-15, "threshold entropy");
    check(keel::is_nan(stem::wavelet::entropy(v_nan, stem::wavelet::EntropyKind::Shannon)), "entropy Shannon NaN");
    check(keel::is_nan(stem::wavelet::entropy(v_nan, stem::wavelet::EntropyKind::LogEnergy)), "entropy LogEnergy NaN");
    check(keel::is_nan(stem::wavelet::entropy(v_nan, stem::wavelet::EntropyKind::Threshold, 1.0)),
          "entropy Threshold NaN");
    check(keel::is_nan(stem::wavelet::entropy(v_nan, stem::wavelet::EntropyKind::Sure, 1.0)), "entropy Sure NaN");
    check(keel::is_nan(stem::wavelet::entropy(v_nan, stem::wavelet::EntropyKind::Norm, 2.0)), "entropy Norm NaN");
    check(keel::is_nan(stem::wavelet::entropy(v, stem::wavelet::EntropyKind::Sure, keel::kNaN)),
          "entropy Sure NaN param");

    const keel::f64 huge_e[1] = {1e200};
    check(keel::is_finite(stem::wavelet::entropy(huge_e, stem::wavelet::EntropyKind::LogEnergy)),
          "entropy LogEnergy 1e200 finite");
}

void test_multilevel_haar_dyad() {
    const auto fb = stem::wavelet::lookup_filters("db3").value();

    keel::f64 sig[24];
    for (keel::usize i = 0; i < 24; ++i) {
        sig[i] = keel::sin(0.25 * keel::as<keel::f64>(i)) + 0.3 * keel::as<keel::f64>(i % 5);
    }

    auto dec = stem::wavelet::wavedec(sig, 3, fb).value();
    keel::f64 ed[3]{};
    auto ea_res = stem::wavelet::wenergy(dec.c, dec.l, ed);
    check(ea_res.is_ok(), "wenergy ok");
    const keel::f64 ea = ea_res.value();
    check_near(ea + ed[0] + ed[1] + ed[2], 100.0, 1e-10, "wenergy sums to 100%");

    // wenergy overflow/underflow safety (1e200 and 1e-200)
    keel::Array<keel::f64> c_big(dec.c.size());
    keel::Array<keel::f64> c_tiny(dec.c.size());
    for (keel::usize i = 0; i < dec.c.size(); ++i) {
        c_big[i] = dec.c[i] * 1e200;
        c_tiny[i] = dec.c[i] * 1e-200;
    }
    keel::f64 ed_b[3]{}, ed_t[3]{};
    auto ea_b = stem::wavelet::wenergy(c_big, dec.l, ed_b);
    check(ea_b.is_ok(), "wenergy 1e200 ok");
    check_near(ea_b.value(), ea, 1e-10, "wenergy 1e200 ea matches");
    check_near(ea_b.value() + ed_b[0] + ed_b[1] + ed_b[2], 100.0, 1e-10, "wenergy 1e200 sums to 100%");
    auto ea_t = stem::wavelet::wenergy(c_tiny, dec.l, ed_t);
    check(ea_t.is_ok(), "wenergy 1e-200 ok");
    check_near(ea_t.value(), ea, 1e-10, "wenergy 1e-200 ea matches");
    check_near(ea_t.value() + ed_t[0] + ed_t[1] + ed_t[2], 100.0, 1e-10, "wenergy 1e-200 sums to 100%");

    // wrcoef: A3 + D2 + D1 + D0 == original signal (0-based detail levels 0..2)
    auto a3 = stem::wavelet::wrcoef(dec.c, dec.l, fb.lo_r, fb.hi_r, false, 3).value();
    auto d2 = stem::wavelet::wrcoef(dec.c, dec.l, fb.lo_r, fb.hi_r, true, 2).value();
    auto d1 = stem::wavelet::wrcoef(dec.c, dec.l, fb.lo_r, fb.hi_r, true, 1).value();
    auto d0 = stem::wavelet::wrcoef(dec.c, dec.l, fb.lo_r, fb.hi_r, true, 0).value();
    check(a3.size() == 24 && d0.size() == 24, "wrcoef length");
    for (keel::usize i = 0; i < 24; ++i) {
        check_near(a3[i] + d2[i] + d1[i] + d0[i], sig[i], 1e-10, "wrcoef perfect sum");
    }

    // upcoef & exact integer wmaxlev
    const keel::f64 impulse[1] = {1.0};
    auto up = stem::wavelet::upcoef(impulse, fb, false, 2);
    check(up.is_ok() && up.value().size() > 0, "upcoef non-empty");
    auto up0 = stem::wavelet::upcoef(sig, fb, false, 0, 10);
    check(up0.is_ok() && up0.value().size() == 10, "upcoef level 0 crop");
    check(stem::wavelet::wmaxlev(64, 6) == 3, "wmaxlev(64, db3)");
    check(stem::wavelet::wmaxlev(10, 6) == 1, "wmaxlev(10, db3) exact boundary");
    check(stem::wavelet::wmaxlev(9, 6) == 0, "wmaxlev(9, db3)");
    check(stem::wavelet::wmaxlev(keel::as<keel::usize>(1) << 55, 2) == 55, "wmaxlev(2^55, haar)");

    // 2D multilevel roundtrip
    keel::f64 img[10 * 12];
    for (keel::usize i = 0; i < 120; ++i) {
        img[i] = keel::sin(0.1 * keel::as<keel::f64>(i)) + keel::as<keel::f64>(i % 9);
    }
    auto dec2 = stem::wavelet::wavedec2(keel::MatRef<keel::f64>(img, 10, 12), 2, fb).value();
    auto rec2 = stem::wavelet::waverec2(dec2.c, dec2.s_rows, dec2.s_cols, fb).value();
    check(rec2.rows == 10 && rec2.cols == 12, "waverec2 shape");
    for (keel::usize i = 0; i < 120; ++i) {
        check_near(rec2.out[i], img[i], 1e-9, "wavedec2/waverec2 roundtrip");
    }
    auto dh0 = stem::wavelet::detcoef2(dec2.c, dec2.s_rows, dec2.s_cols,
                                       stem::wavelet::Detail2D::Horizontal, 0)
                   .value();
    check(dh0.rows == dec2.s_rows[2] && dh0.cols == dec2.s_cols[2], "detcoef2 shape");

    stem::wavelet::FilterBank bad_fb;
    check(stem::wavelet::wavedec2(keel::MatRef<keel::f64>(img, 10, 12), 2, bad_fb).is_err(),
          "wavedec2 invalid fb rejected");
    check(stem::wavelet::waverec2(dec2.c, dec2.s_rows, dec2.s_cols, bad_fb).is_err(),
          "waverec2 invalid fb rejected");

    // Haar orthogonal, integer lifting, and complex roundtrip
    const keel::f64 hx[8] = {3.0, 7.0, -2.0, 5.0, 11.0, 0.0, 4.0, -8.0};
    keel::f64 ha[4]{}, hd[4]{}, hrec[8]{};
    check(stem::wavelet::haar_max_level(8) == 3, "haar_max_level(8)");
    check(stem::wavelet::haar_max_level(0) == 0, "haar_max_level(0)");
    check(stem::wavelet::haar_step(hx, ha, hd).is_ok(), "haar_step orth");
    check(stem::wavelet::ihaar_step(ha, hd, hrec).is_ok(), "ihaar_step orth");
    for (keel::usize i = 0; i < 8; ++i) check_near(hrec[i], hx[i], 1e-14, "haar orth roundtrip");

    check(stem::wavelet::haar_step(hx, true, ha, hd).is_ok(), "haar_step int");
    check(stem::wavelet::ihaar_step(ha, hd, true, hrec).is_ok(), "ihaar_step int");
    for (keel::usize i = 0; i < 8; ++i) check_near(hrec[i], hx[i], 1e-15, "haar integer lifting roundtrip");

    const keel::c64 hxc[4] = {keel::c64(1.0, 2.0), keel::c64(-3.0, 4.0), keel::c64(5.0, -1.0), keel::c64(0.5, 2.5)};
    keel::c64 hac[2]{}, hdc[2]{}, hrecc[4]{};
    check(stem::wavelet::haar_step(hxc, hac, hdc).is_ok(), "haar_step c64");
    check(stem::wavelet::ihaar_step(hac, hdc, hrecc).is_ok(), "ihaar_step c64");
    for (keel::usize i = 0; i < 4; ++i) {
        check_near(hrecc[i].real(), hxc[i].real(), 1e-14, "haar_c64 roundtrip re");
        check_near(hrecc[i].imag(), hxc[i].imag(), 1e-14, "haar_c64 roundtrip im");
    }

    // Dyadic down/up including in-place aliasing regression
    keel::f64 dd[4]{}, du[9]{};
    check(stem::wavelet::dyaddown_1d(hx, false, dd).is_ok(), "dyaddown");
    check_near(dd[0], 7.0, 1e-15, "dyaddown even 0");
    check(stem::wavelet::dyadup_1d(dd, false, du).is_ok(), "dyadup");
    check_near(du[0], 7.0, 1e-15, "dyadup 0");
    check_near(du[1], 0.0, 1e-15, "dyadup 1");
    check_near(du[2], 5.0, 1e-15, "dyadup 2");

    // In-place dyadup_1d (pad_ends = false and true)
    keel::f64 inplace_u[9] = {10.0, 20.0, 30.0, 40.0, 0.0, 0.0, 0.0, 0.0, 0.0};
    check(stem::wavelet::dyadup_1d(keel::ArrayRef<keel::f64>(inplace_u, 4), false,
                                   keel::MutArrayRef<keel::f64>(inplace_u, 7))
              .is_ok(),
          "dyadup inplace false");
    check_near(inplace_u[0], 10.0, 1e-15, "dyadup inplace false [0]");
    check_near(inplace_u[1], 0.0, 1e-15, "dyadup inplace false [1]");
    check_near(inplace_u[2], 20.0, 1e-15, "dyadup inplace false [2]");
    check_near(inplace_u[6], 40.0, 1e-15, "dyadup inplace false [6]");

    keel::f64 inplace_p[9] = {10.0, 20.0, 30.0, 40.0, 0.0, 0.0, 0.0, 0.0, 0.0};
    check(stem::wavelet::dyadup_1d(keel::ArrayRef<keel::f64>(inplace_p, 4), true,
                                   keel::MutArrayRef<keel::f64>(inplace_p, 9))
              .is_ok(),
          "dyadup inplace true");
    check_near(inplace_p[0], 0.0, 1e-15, "dyadup inplace true [0]");
    check_near(inplace_p[1], 10.0, 1e-15, "dyadup inplace true [1]");
    check_near(inplace_p[3], 20.0, 1e-15, "dyadup inplace true [3]");
    check_near(inplace_p[7], 40.0, 1e-15, "dyadup inplace true [7]");
    check_near(inplace_p[8], 0.0, 1e-15, "dyadup inplace true [8]");
}

void test_shapes_centfrq_cwt() {
    keel::f64 x[11]{}, psi[11]{};
    check(stem::wavelet::mexihat(-5.0, 5.0, psi, x).is_ok(), "mexihat ok");
    check_near(x[5], 0.0, 1e-15, "mexihat center x");
    check(psi[5] > 0.8, "mexihat peak > 0.8");

    check(stem::wavelet::morlet(-4.0, 4.0, psi, x).is_ok(), "morlet ok");
    check_near(psi[5], 1.0, 1e-15, "morlet(0) == 1");
    check_near(stem::wavelet::meyeraux(0.5), 0.5, 1e-15, "meyeraux(0.5) == 0.5");
    check(keel::is_nan(stem::wavelet::meyeraux(keel::kNaN)), "meyeraux(NaN) == NaN");

    check(stem::wavelet::gauswavf(-5.0, 5.0, 2, psi, x).is_ok(), "gauswavf ok");
    check(keel::is_finite(psi[5]), "gauswavf finite");

    // cgauwavf including reversed bounds lb > ub regression
    keel::c64 cpsi[11]{}, cpsi_rev[11]{};
    keel::f64 x_rev[11]{};
    check(stem::wavelet::cgauwavf(-5.0, 5.0, 1, cpsi, x).is_ok(), "cgauwavf ok");
    check(stem::wavelet::cgauwavf(5.0, -5.0, 1, cpsi_rev, x_rev).is_ok(), "cgauwavf rev ok");
    check(keel::abs(cpsi[5]) > 0.0, "cgauwavf non-zero");
    check_near(cpsi_rev[5].imag(), cpsi[5].imag(), 1e-14, "cgauwavf reversed bounds preserves norm");

    // fbspwavf with odd m=3 across negative sinc lobes (integer power, never NaN)
    keel::c64 fbsp_out[41]{};
    keel::f64 fbsp_x[41]{};
    check(stem::wavelet::fbspwavf(-20.0, 20.0, 3, 1.0, 1.5, fbsp_out, fbsp_x).is_ok(), "fbspwavf ok");
    bool all_fbsp_finite = true;
    for (keel::usize i = 0; i < 41; ++i) {
        if (!keel::is_finite(fbsp_out[i].real()) || !keel::is_finite(fbsp_out[i].imag())) {
            all_fbsp_finite = false;
        }
    }
    check(all_fbsp_finite, "fbspwavf odd m=3 all finite");

    auto cf_morl = stem::wavelet::centfrq("morl", 8, true);
    check(cf_morl.is_ok(), "centfrq morl ok");
    check_near(cf_morl.value().freq, 0.8125, 0.05, "centfrq morl ~0.8125");
    check(cf_morl.value().recfreq_real.size() == cf_morl.value().xval.size(), "centfrq recfreq size");

    auto cf_db4 = stem::wavelet::centfrq("db4", 8, false);
    check(cf_db4.is_ok() && cf_db4.value().freq > 0.5 && cf_db4.value().freq < 1.0, "centfrq db4");
    auto cf_bad = stem::wavelet::centfrq("notawavelet", 8, false);
    check(cf_bad.is_err(), "centfrq invalid name");

    // CWT peak frequency check on a 50 Hz tone sampled at 500 Hz
    constexpr keel::f64 kFs = 500.0;
    constexpr keel::usize kN = 256;
    keel::Array<keel::f64> tone(kN);
    for (keel::usize i = 0; i < kN; ++i) {
        tone[i] = keel::sin(keel::kTau * 50.0 * keel::as<keel::f64>(i) / kFs);
    }
    const stem::wavelet::CwtWavelet waves[3] = {
        stem::wavelet::CwtWavelet::Morse,
        stem::wavelet::CwtWavelet::Amor,
        stem::wavelet::CwtWavelet::Bump,
    };
    for (keel::usize w = 0; w < 3; ++w) {
        stem::wavelet::CwtOptions opts{};
        opts.wavelet = waves[w];
        opts.voices_per_octave = 10;
        auto res_or = stem::wavelet::cwt(tone, kFs, opts);
        check(res_or.is_ok(), "cwt ok");
        const auto& res = res_or.value();
        check(res.num_scales > 5 && res.num_samples == kN, "cwt dims");
        keel::usize best_s = 0;
        keel::f64 best_mag = -1.0;
        for (keel::usize s = 0; s < res.num_scales; ++s) {
            const keel::f64 m = keel::abs(res.cfs[s + (kN / 2) * res.num_scales]);
            if (m > best_mag) {
                best_mag = m;
                best_s = s;
            }
        }
        check_near(res.freqs[best_s], 50.0, 5.0, "cwt peak frequency ~50 Hz");
    }

    // CWT invalid frequency limits rejected
    stem::wavelet::CwtOptions bad_opts{};
    bad_opts.fmin = 100.0;
    bad_opts.fmax = 50.0;
    check(stem::wavelet::cwt(tone, kFs, bad_opts).is_err(), "cwt fmax <= fmin rejected");
    bad_opts.fmin = -1.0;
    bad_opts.fmax = 50.0;
    check(stem::wavelet::cwt(tone, kFs, bad_opts).is_err(), "cwt negative fmin rejected");
}

void test_wextend() {
    const keel::f64 x[5] = {1.0, 2.0, 3.0, 4.0, 5.0};
    auto sym = stem::wavelet::wextend_1d(x, 2, stem::wavelet::ExtendSide::Both, stem::wavelet::ExtendMode::Sym).value();
    check(sym.size() == 9 && sym[0] == 2.0 && sym[1] == 1.0 && sym[7] == 5.0 && sym[8] == 4.0, "wextend sym");

    auto symw =
        stem::wavelet::wextend_1d(x, 2, stem::wavelet::ExtendSide::Both, stem::wavelet::ExtendMode::SymW).value();
    check(symw.size() == 9 && symw[0] == 3.0 && symw[1] == 2.0 && symw[7] == 4.0 && symw[8] == 3.0, "wextend symw");

    auto sp1 =
        stem::wavelet::wextend_1d(x, 2, stem::wavelet::ExtendSide::Both, stem::wavelet::ExtendMode::Sp1).value();
    check(sp1.size() == 9 && sp1[0] == -1.0 && sp1[1] == 0.0 && sp1[7] == 6.0 && sp1[8] == 7.0, "wextend sp1");

    auto per =
        stem::wavelet::wextend_1d(x, 2, stem::wavelet::ExtendSide::Both, stem::wavelet::ExtendMode::Per).value();
    check(per.size() == 10 && per[0] == 5.0 && per[1] == 5.0 && per[7] == 5.0 && per[8] == 1.0, "wextend per odd pad");

    // Regression: lf > n across ALL 9 modes on non-linear [1, 4, 2] with lf = 7
    const keel::f64 x3[3] = {1.0, 4.0, 2.0};
    auto asym_long =
        stem::wavelet::wextend_1d(x3, 7, stem::wavelet::ExtendSide::Both, stem::wavelet::ExtendMode::Asym).value();
    const keel::f64 exp_asym[17] = {-1, 1, 4, 2, -2, -4, -1, 1, 4, 2, -2, -4, -1, 1, 4, 2, -2};
    check(asym_long.size() == 17, "wextend asym lf>n size");
    for (keel::usize i = 0; i < 17; ++i) check_near(asym_long[i], exp_asym[i], 1e-15, "wextend asym lf>n");

    auto asymw_long =
        stem::wavelet::wextend_1d(x3, 7, stem::wavelet::ExtendSide::Both, stem::wavelet::ExtendMode::AsymW).value();
    const keel::f64 exp_asymw[17] = {0, -2, -4, -1, 2, 0, -2, 1, 4, 2, 0, 3, 6, 4, 2, 5, 8};
    check(asymw_long.size() == 17, "wextend asymw lf>n size");
    for (keel::usize i = 0; i < 17; ++i) check_near(asymw_long[i], exp_asymw[i], 1e-15, "wextend asymw lf>n");

    auto per_long =
        stem::wavelet::wextend_1d(x3, 7, stem::wavelet::ExtendSide::Both, stem::wavelet::ExtendMode::Per).value();
    check(per_long.size() == 18 && per_long[0] == 4.0 && per_long[17] == 2.0, "wextend per lf>n");

    auto ppd_long =
        stem::wavelet::wextend_1d(x3, 7, stem::wavelet::ExtendSide::Both, stem::wavelet::ExtendMode::Ppd).value();
    check(ppd_long.size() == 17 && ppd_long[0] == 2.0 && ppd_long[16] == 1.0, "wextend ppd lf>n");

    // Regression: n == 1 and empty input across all 9 modes (no OOB/crash)
    const keel::f64 x1[1] = {5.0};
    const stem::wavelet::ExtendMode all_modes[9] = {
        stem::wavelet::ExtendMode::Sym,   stem::wavelet::ExtendMode::SymW, stem::wavelet::ExtendMode::Asym,
        stem::wavelet::ExtendMode::AsymW, stem::wavelet::ExtendMode::Sp0,  stem::wavelet::ExtendMode::Sp1,
        stem::wavelet::ExtendMode::Per,   stem::wavelet::ExtendMode::Zpd,  stem::wavelet::ExtendMode::Ppd,
    };
    for (keel::usize m = 0; m < 9; ++m) {
        auto y1 = stem::wavelet::wextend_1d(x1, 3, stem::wavelet::ExtendSide::Both, all_modes[m]);
        const keel::usize exp_len = (all_modes[m] == stem::wavelet::ExtendMode::Per) ? 8 : 7;
        check(y1.is_ok() && y1.value().size() == exp_len, "wextend n=1 length");
        auto y0 = stem::wavelet::wextend_1d(keel::ArrayRef<keel::f64>{}, 3, stem::wavelet::ExtendSide::Both,
                                            all_modes[m]);
        check(y0.is_err(), "wextend empty rejected");
    }

    const keel::c64 xc[3] = {keel::c64(1.0, 2.0), keel::c64(3.0, 4.0), keel::c64(5.0, 6.0)};
    auto zc =
        stem::wavelet::wextend_1d(xc, 1, stem::wavelet::ExtendSide::Left, stem::wavelet::ExtendMode::Zpd).value();
    check(zc.size() == 4 && zc[0] == keel::c64(0.0, 0.0) && zc[1] == keel::c64(1.0, 2.0), "wextend c64 zpd left");
}

template <typename T>
bool write_bin(keel::StringRef dir, keel::StringRef name, const T* data, keel::usize count) {
    keel::String path(dir);
    keel::path_append(path, name);
    const keel::u8* bytes = reinterpret_cast<const keel::u8*>(data);
    const keel::Error err = keel::fs_write_file(path, keel::ArrayRef<keel::u8>(bytes, count * sizeof(T)));
    return err.is_ok();
}

keel::i32 dump_reference(keel::StringRef dir) {
    // 1. All 55 filter banks
    for (keel::usize idx = 0; idx < 55; ++idx) {
        auto fb_res = stem::wavelet::lookup_filters(kAll55Wavelets[idx]);
        if (!fb_res.is_ok()) return 2;
        const auto& fb = fb_res.value();
        keel::String base_lo_d = keel::format("fb_%s_lod.bin", kAll55Wavelets[idx]);
        keel::String base_hi_d = keel::format("fb_%s_hid.bin", kAll55Wavelets[idx]);
        keel::String base_lo_r = keel::format("fb_%s_lor.bin", kAll55Wavelets[idx]);
        keel::String base_hi_r = keel::format("fb_%s_hir.bin", kAll55Wavelets[idx]);
        if (!write_bin(dir, base_lo_d, fb.lo_d.data(), fb.lo_d.size())) return 2;
        if (!write_bin(dir, base_hi_d, fb.hi_d.data(), fb.hi_d.size())) return 2;
        if (!write_bin(dir, base_lo_r, fb.lo_r.data(), fb.lo_r.size())) return 2;
        if (!write_bin(dir, base_hi_r, fb.hi_r.data(), fb.hi_r.size())) return 2;
    }

    // 2. Signals & 1D DWT/IDWT/wavedec/waverec/wrcoef/upcoef/wenergy/denoise
    keel::f64 sig16[16];
    for (keel::usize i = 0; i < 16; ++i) {
        sig16[i] = keel::sin(0.3 * keel::as<keel::f64>(i)) + 0.5 * keel::cos(0.7 * keel::as<keel::f64>(i));
    }
    if (!write_bin(dir, "sig16.bin", sig16, 16)) return 2;

    const keel::f64 sig3[3] = {1.0, 2.0, 3.0};
    if (!write_bin(dir, "sig3.bin", sig3, 3)) return 2;

    const char* dwt_waves[6] = {"haar", "db4", "sym4", "coif2", "bior2.4", "rbio4.4"};
    for (const char* wn : dwt_waves) {
        const auto fb = stem::wavelet::lookup_filters(wn).value();
        auto d1 = stem::wavelet::dwt(sig16, fb.lo_d, fb.hi_d).value();
        auto r1 = stem::wavelet::idwt(d1.ca, d1.cd, fb.lo_r, fb.hi_r, 16).value();
        auto dec = stem::wavelet::wavedec(sig16, 3, fb).value();
        auto wrec = stem::wavelet::waverec(dec.c, dec.l, fb).value();
        if (!write_bin(dir, keel::format("dwt_%s_ca.bin", wn), d1.ca.data(), d1.ca.size())) return 2;
        if (!write_bin(dir, keel::format("dwt_%s_cd.bin", wn), d1.cd.data(), d1.cd.size())) return 2;
        if (!write_bin(dir, keel::format("idwt_%s.bin", wn), r1.data(), r1.size())) return 2;
        if (!write_bin(dir, keel::format("wavedec_%s_c.bin", wn), dec.c.data(), dec.c.size())) return 2;
        if (!write_bin(dir, keel::format("waverec_%s.bin", wn), wrec.data(), wrec.size())) return 2;
    }

    // Short signal n=3 with db4 + idwt([], cd)
    {
        const auto db4 = stem::wavelet::lookup_filters("db4").value();
        auto d3 = stem::wavelet::dwt(sig3, db4.lo_d, db4.hi_d).value();
        auto r3_d = stem::wavelet::idwt(keel::ArrayRef<keel::f64>{}, d3.cd, db4.lo_r, db4.hi_r).value();
        if (!write_bin(dir, "dwt_short_ca.bin", d3.ca.data(), d3.ca.size())) return 2;
        if (!write_bin(dir, "dwt_short_cd.bin", d3.cd.data(), d3.cd.size())) return 2;
        if (!write_bin(dir, "idwt_short_donly.bin", r3_d.data(), r3_d.size())) return 2;
    }

    // Multilevel utilities on db3
    {
        const auto db3 = stem::wavelet::lookup_filters("db3").value();
        auto dec = stem::wavelet::wavedec(sig16, 3, db3).value();
        keel::f64 ed[3]{};
        auto ea_res = stem::wavelet::wenergy(dec.c, dec.l, ed);
        if (!ea_res.is_ok()) return 2;
        const keel::f64 en[4] = {ea_res.value(), ed[0], ed[1], ed[2]};
        if (!write_bin(dir, "wenergy_db3.bin", en, 4)) return 2;

        auto a2 = stem::wavelet::wrcoef(dec.c, dec.l, db3.lo_r, db3.hi_r, false, 2).value();
        auto d2 = stem::wavelet::wrcoef(dec.c, dec.l, db3.lo_r, db3.hi_r, true, 1).value();
        if (!write_bin(dir, "wrcoef_a2.bin", a2.data(), a2.size())) return 2;
        if (!write_bin(dir, "wrcoef_d2.bin", d2.data(), d2.size())) return 2;

        auto up_a = stem::wavelet::upcoef(sig3, db3, false, 2).value();
        auto up_d = stem::wavelet::upcoef(sig3, db3, true, 1).value();
        auto up_crop = stem::wavelet::upcoef(sig3, db3, false, 2, 10).value();
        if (!write_bin(dir, "upcoef_a2.bin", up_a.data(), up_a.size())) return 2;
        if (!write_bin(dir, "upcoef_d1.bin", up_d.data(), up_d.size())) return 2;
        if (!write_bin(dir, "upcoef_a2_crop10.bin", up_crop.data(), up_crop.size())) return 2;
    }

    // 3. 2D DWT / IDWT / wavedec2 / waverec2
    {
        const auto db2 = stem::wavelet::lookup_filters("db2").value();
        keel::f64 img[6 * 8];
        for (keel::usize i = 0; i < 48; ++i) img[i] = keel::as<keel::f64>(i % 7) - 3.0;
        if (!write_bin(dir, "img6x8.bin", img, 48)) return 2;
        auto d2 = stem::wavelet::dwt2(keel::MatRef<keel::f64>(img, 6, 8), db2).value();
        auto r2 =
            stem::wavelet::idwt2(d2.ca_view(), d2.ch_view(), d2.cv_view(), d2.cd_view(), db2, 6, 8)
                .value();
        if (!write_bin(dir, "dwt2_ca.bin", d2.ca.data(), d2.ca.size())) return 2;
        if (!write_bin(dir, "dwt2_ch.bin", d2.ch.data(), d2.ch.size())) return 2;
        if (!write_bin(dir, "dwt2_cv.bin", d2.cv.data(), d2.cv.size())) return 2;
        if (!write_bin(dir, "dwt2_cd.bin", d2.cd.data(), d2.cd.size())) return 2;
        if (!write_bin(dir, "idwt2_rec.bin", r2.out.data(), r2.out.size())) return 2;

        auto dec2 = stem::wavelet::wavedec2(keel::MatRef<keel::f64>(img, 6, 8), 2, db2).value();
        auto rec2 = stem::wavelet::waverec2(dec2.c, dec2.s_rows, dec2.s_cols, db2).value();
        if (!write_bin(dir, "wavedec2_c.bin", dec2.c.data(), dec2.c.size())) return 2;
        if (!write_bin(dir, "waverec2_rec.bin", rec2.out.data(), rec2.out.size())) return 2;
    }

    // 4. SWT & MODWT & IMODWT
    {
        const auto db2 = stem::wavelet::lookup_filters("db2").value();
        auto sw = stem::wavelet::swt_ad(sig16, 2, db2.lo_d, db2.hi_d).value();
        if (!write_bin(dir, "swt_swa.bin", sw.swa.data(), sw.swa.size())) return 2;
        if (!write_bin(dir, "swt_swd.bin", sw.swd.data(), sw.swd.size())) return 2;

        keel::f64 sig16_sh[16];
        for (keel::usize i = 0; i < 16; ++i) sig16_sh[i] = sig16[(i + 3) % 16];
        auto sw_sh = stem::wavelet::swt_ad(sig16_sh, 2, db2.lo_d, db2.hi_d).value();
        if (!write_bin(dir, "swt_swa_sh3.bin", sw_sh.swa.data(), sw_sh.swa.size())) return 2;
        if (!write_bin(dir, "swt_swd_sh3.bin", sw_sh.swd.data(), sw_sh.swd.size())) return 2;

        auto mw = stem::wavelet::modwt(sig16, 2, db2).value();
        auto imw = stem::wavelet::imodwt(mw.view(), db2).value();
        if (!write_bin(dir, "modwt_db2.bin", mw.w.data(), mw.w.size())) return 2;
        if (!write_bin(dir, "imodwt_db2.bin", imw.data(), imw.size())) return 2;
    }

    // 5. Denoise / threshold / entropy
    {
        const keel::f64 v[4] = {-2.0, 0.0, 0.5, 3.0};
        keel::f64 t_soft[4]{}, t_hard[4]{};
        if (!stem::wavelet::threshold_soft(v, 1.0, t_soft).is_ok()) return 2;
        if (!stem::wavelet::threshold_hard(v, 1.0, t_hard).is_ok()) return 2;
        const keel::f64 c_mad[6] = {1.0, -2.0, 3.0, -4.0, 5.0, -6.0};
        auto mad_res = stem::wavelet::noise_sigma_mad(c_mad);
        if (!mad_res.is_ok()) return 2;
        const keel::f64 mad = mad_res.value();
        const keel::f64 ents[5] = {
            stem::wavelet::entropy(v, stem::wavelet::EntropyKind::Shannon),
            stem::wavelet::entropy(v, stem::wavelet::EntropyKind::LogEnergy),
            stem::wavelet::entropy(v, stem::wavelet::EntropyKind::Threshold, 1.0),
            stem::wavelet::entropy(v, stem::wavelet::EntropyKind::Sure, 1.0),
            stem::wavelet::entropy(v, stem::wavelet::EntropyKind::Norm, 1.5),
        };
        if (!write_bin(dir, "thresh_soft.bin", t_soft, 4)) return 2;
        if (!write_bin(dir, "thresh_hard.bin", t_hard, 4)) return 2;
        if (!write_bin(dir, "noise_mad.bin", &mad, 1)) return 2;
        if (!write_bin(dir, "entropies.bin", ents, 5)) return 2;

        const auto db4 = stem::wavelet::lookup_filters("db4").value();
        auto dn = stem::wavelet::denoise_visushrink(sig16, 2, db4).value();
        if (!write_bin(dir, "denoise_visu.bin", dn.data(), dn.size())) return 2;
    }

    // 6. All 9 wextend modes on nonlinear [1, 4, 2] with lf=7 (lf > n)
    {
        const keel::f64 x3[3] = {1.0, 4.0, 2.0};
        const stem::wavelet::ExtendMode modes[9] = {
            stem::wavelet::ExtendMode::Sym,   stem::wavelet::ExtendMode::SymW, stem::wavelet::ExtendMode::Asym,
            stem::wavelet::ExtendMode::AsymW, stem::wavelet::ExtendMode::Sp0,  stem::wavelet::ExtendMode::Sp1,
            stem::wavelet::ExtendMode::Per,   stem::wavelet::ExtendMode::Zpd,  stem::wavelet::ExtendMode::Ppd,
        };
        const char* mnames[9] = {"sym", "symw", "asym", "asymw", "sp0", "sp1", "per", "zpd", "ppd"};
        for (keel::usize m = 0; m < 9; ++m) {
            auto y = stem::wavelet::wextend_1d(x3, 7, stem::wavelet::ExtendSide::Both, modes[m]).value();
            if (!write_bin(dir, keel::format("wext_%s.bin", mnames[m]), y.data(), y.size())) return 2;
        }
    }

    // 7. Continuous wavelet shapes, centfrq, wavefun_psi, and CWT
    {
        constexpr keel::usize kM = 101;
        keel::f64 gx[kM]{}, gp[kM]{};
        keel::c64 cp[kM]{};

        if (!stem::wavelet::mexihat(-5.0, 5.0, gp, gx).is_ok()) return 2;
        if (!write_bin(dir, "shape_mexihat.bin", gp, kM)) return 2;

        if (!stem::wavelet::morlet(-4.0, 4.0, gp, gx).is_ok()) return 2;
        if (!write_bin(dir, "shape_morlet.bin", gp, kM)) return 2;

        const keel::f64 mv_in[6] = {-0.5, 0.0, 0.25, 0.5, 1.0, 1.5};
        keel::f64 mv_out[6]{};
        if (!stem::wavelet::meyeraux(mv_in, mv_out).is_ok()) return 2;
        if (!write_bin(dir, "shape_meyeraux.bin", mv_out, 6)) return 2;

        if (!stem::wavelet::shanwavf(-20.0, 20.0, 1.0, 1.5, cp, gx).is_ok()) return 2;
        if (!write_bin(dir, "shape_shan.bin", cp, kM)) return 2;

        if (!stem::wavelet::cmorwavf(-8.0, 8.0, 1.5, 1.0, cp, gx).is_ok()) return 2;
        if (!write_bin(dir, "shape_cmor.bin", cp, kM)) return 2;

        if (!stem::wavelet::fbspwavf(-20.0, 20.0, 2, 1.0, 1.5, cp, gx).is_ok()) return 2;
        if (!write_bin(dir, "shape_fbsp.bin", cp, kM)) return 2;

        for (keel::i32 p = 1; p <= 8; ++p) {
            if (!stem::wavelet::gauswavf(-5.0, 5.0, p, gp, gx).is_ok()) return 2;
            if (!write_bin(dir, keel::format("shape_gaus%d.bin", p), gp, kM)) return 2;
            if (!stem::wavelet::cgauwavf(-5.0, 5.0, p, cp, gx).is_ok()) return 2;
            if (!write_bin(dir, keel::format("shape_cgau%d.bin", p), cp, kM)) return 2;
        }

        const char* cf_names[9] = {"morl", "mexh", "haar", "db4", "sym4", "coif2", "bior2.4", "cmor1.5-1", "cgau4"};
        keel::f64 cfs[9]{};
        for (keel::usize i = 0; i < 9; ++i) {
            auto r = stem::wavelet::centfrq(cf_names[i], 8, false);
            if (!r.is_ok()) return 2;
            cfs[i] = r.value().freq;
        }
        if (!write_bin(dir, "centfrqs.bin", cfs, 9)) return 2;

        auto wf_db4 = stem::wavelet::wavefun_psi("db4", 6);
        if (!wf_db4.is_ok()) return 2;
        if (!write_bin(dir, "wavefun_db4_psi.bin", wf_db4.value().psi_real.data(), wf_db4.value().psi_real.size()))
            return 2;

        constexpr keel::f64 kFs = 500.0;
        constexpr keel::usize kN = 256;
        keel::Array<keel::f64> tone(kN);
        for (keel::usize i = 0; i < kN; ++i) {
            tone[i] = keel::sin(keel::kTau * 50.0 * keel::as<keel::f64>(i) / kFs);
        }
        const stem::wavelet::CwtWavelet cwaves[3] = {
            stem::wavelet::CwtWavelet::Morse,
            stem::wavelet::CwtWavelet::Amor,
            stem::wavelet::CwtWavelet::Bump,
        };
        const char* cnames[3] = {"morse", "amor", "bump"};
        for (keel::usize w = 0; w < 3; ++w) {
            stem::wavelet::CwtOptions opts{};
            opts.wavelet = cwaves[w];
            opts.voices_per_octave = 10;
            auto r = stem::wavelet::cwt(tone, kFs, opts).value();
            if (!write_bin(dir, keel::format("cwt_%s_cfs.bin", cnames[w]), r.cfs.data(), r.cfs.size())) return 2;
            if (!write_bin(dir, keel::format("cwt_%s_freqs.bin", cnames[w]), r.freqs.data(), r.freqs.size())) return 2;
            if (!write_bin(dir, keel::format("cwt_%s_coi.bin", cnames[w]), r.coi.data(), r.coi.size())) return 2;
        }
    }

    return 0;
}

void test_2d_dyad_and_wextend2d() {
    const keel::f64 m4[4] = {1.0, 2.0, 3.0, 4.0}; // 2x2 col-major
    auto ext2 = stem::wavelet::wextend_2d(
        keel::MatRef<keel::f64>(keel::ArrayRef<keel::f64>(m4, 4), 2u, 2u), 1, 1, true, true,
        stem::wavelet::ExtendSide::Both, stem::wavelet::ExtendSide::Both,
        stem::wavelet::ExtendMode::Sym);
    check(ext2.is_ok(), "wextend_2d ok");
    check(ext2->rows == 4u && ext2->cols == 4u, "wextend_2d dims");

    keel::f64 kept[4]{};
    stem::wavelet::wkeep_2d_submatrix(
        keel::MatRef<keel::f64>(ext2->data.as_ref(), 4u, 4u), 1u, 1u,
        keel::MutMatRef<keel::f64>(keel::MutArrayRef<keel::f64>(kept, 4), 2u, 2u));
    for (keel::usize i = 0u; i < 4u; ++i) check_near(kept[i], m4[i], 1e-12, "wkeep_2d_submatrix");

    keel::f64 up2[9]{};
    keel::f64 dn2[4]{};
    check(stem::wavelet::dyadup_2d(
              keel::MatRef<keel::f64>(keel::ArrayRef<keel::f64>(m4, 4), 2u, 2u), false,
              stem::wavelet::DyadAxis::Both,
              keel::MutMatRef<keel::f64>(keel::MutArrayRef<keel::f64>(up2, 9), 3u, 3u))
              .is_ok(),
          "dyadup_2d ok");
    check(stem::wavelet::dyaddown_2d(
              keel::MatRef<keel::f64>(keel::ArrayRef<keel::f64>(up2, 9), 3u, 3u), true,
              stem::wavelet::DyadAxis::Both,
              keel::MutMatRef<keel::f64>(keel::MutArrayRef<keel::f64>(dn2, 4), 2u, 2u))
              .is_ok(),
          "dyaddown_2d ok");
    for (keel::usize i = 0u; i < 4u; ++i) check_near(dn2[i], m4[i], 1e-12, "dyaddown_2d roundtrip");
}

void test_stage3b_added_kernels() {
    // scaling_filter
    auto sf = stem::wavelet::scaling_filter("db2");
    check(sf.is_ok() && sf->size() == 4u, "scaling_filter db2");
    keel::f64 sum_sf = 0.0;
    for (keel::usize i = 0u; i < sf->size(); ++i) sum_sf += sf.value()[i];
    check_near(sum_sf, 1.0, 1e-12, "scaling_filter sum == 1");

    // idwt2 complex
    const auto haar = stem::wavelet::lookup_filters("haar").value();
    const keel::c64 cband[1] = {keel::c64(2.0, 4.0)};
    const keel::c64 zband[1] = {keel::c64(0.0, 0.0)};
    auto cid = stem::wavelet::idwt2(keel::MatRef<keel::c64>(cband, 1u, 1u),
                                    keel::MatRef<keel::c64>(zband, 1u, 1u),
                                    keel::MatRef<keel::c64>(zband, 1u, 1u),
                                    keel::MatRef<keel::c64>(zband, 1u, 1u), haar);
    check(cid.is_ok() && cid->rows == 2u && cid->cols == 2u, "idwt2 complex");
    check_near(cid->data[0].imag(), 2.0, 1e-12, "idwt2 complex imag");

    // bookkeeping helpers & detcoef2_slice
    const keel::f64 l_raw[4] = {2.0, 2.0, 4.0, 8.0};
    auto l_parsed = stem::wavelet::parse_bookkeeping_1d(keel::ArrayRef<keel::f64>(l_raw, 4u));
    check(l_parsed.is_ok() && stem::wavelet::bookkeeping_1d_needed(l_parsed->as_ref()) == 8u, "bookkeeping_1d");
    const keel::f64 s_raw[8] = {1.0, 1.0, 2.0, 4.0, 1.0, 1.0, 2.0, 4.0};
    auto s_parsed = stem::wavelet::parse_bookkeeping_2d(keel::MatRef<keel::f64>(s_raw, 4u, 2u));
    check(s_parsed.is_ok(), "bookkeeping_2d");
    auto sl = stem::wavelet::detcoef2_slice(s_parsed->rows.as_ref(), s_parsed->cols.as_ref(),
                                            stem::wavelet::Detail2D::Vertical, 1);
    check(sl.is_ok() && sl->offset == 8u && sl->rows == 2u && sl->cols == 2u, "detcoef2_slice");

    // haart_pyramid / ihaart_pyramid (real + cplx)
    const keel::f64 xh[8] = {1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0};
    auto hp = stem::wavelet::haart_pyramid(keel::MatRef<keel::f64>(xh, 8u, 1u), 0, true);
    check(hp.is_ok() && hp->a_rows == 1u && hp->details.size() == 3u, "haart_pyramid");
    keel::MatRef<keel::f64> drefs[3] = {
        keel::MatRef<keel::f64>(hp->details[0].as_ref(), hp->detail_rows[0], 1u),
        keel::MatRef<keel::f64>(hp->details[1].as_ref(), hp->detail_rows[1], 1u),
        keel::MatRef<keel::f64>(hp->details[2].as_ref(), hp->detail_rows[2], 1u),
    };
    auto ih = stem::wavelet::ihaart_pyramid(keel::MatRef<keel::f64>(hp->a.as_ref(), hp->a_rows, 1u),
                                            keel::ArrayRef<keel::MatRef<keel::f64>>(drefs, 3u), 0, true);
    check(ih.is_ok() && ih->rows == 8u, "ihaart_pyramid real");
    for (keel::usize i = 0u; i < 8u; ++i) check_near(ih->data[i], xh[i], 1e-12, "ihaart_pyramid rt");

    // wpdec_tree / wprec_tree / wpsplt_tree / besttree_prune
    auto wp = stem::wavelet::wpdec_tree(keel::ArrayRef<keel::f64>(xh, 8u), 2, haar,
                                        stem::wavelet::EntropyKind::Shannon, 0.0);
    check(wp.is_ok() && wp->nodes.size() == 7u, "wpdec_tree");
    auto wprec = stem::wavelet::wprec_tree(*wp, haar);
    check(wprec.is_ok() && wprec->size() == 8u, "wprec_tree");
    for (keel::usize i = 0u; i < 8u; ++i) check_near(wprec.value()[i], xh[i], 1e-12, "wprec_tree rt");
    auto wps = stem::wavelet::wpsplt_tree(*wp, 3u, haar, stem::wavelet::EntropyKind::Shannon, 0.0);
    check(wps.is_ok() && wps->tree.depth == 3, "wpsplt_tree");
    auto bt = stem::wavelet::besttree_prune(*wp);
    check(bt.is_ok() && !bt->active_entropy.empty(), "besttree_prune");

    // threshold_real / threshold_complex / median_abs / wnoisest_levels
    const keel::c64 cz[2] = {keel::c64(3.0, 4.0), keel::c64(0.3, 0.4)};
    const keel::f64 tv[2] = {1.0, 1.0};
    keel::c64 cz_out[2]{};
    check(stem::wavelet::threshold_complex(keel::ArrayRef<keel::c64>(cz, 2u),
                                           keel::ArrayRef<keel::f64>(tv, 2u), false,
                                           keel::MutArrayRef<keel::c64>(cz_out, 2u)).is_ok(),
          "threshold_complex");
    check_near(cz_out[0].real(), 2.4, 1e-12, "threshold_complex[0].real");
    check_near(cz_out[1].real(), 0.0, 1e-12, "threshold_complex[1].real");
    auto wdec = stem::wavelet::wavedec(keel::ArrayRef<keel::f64>(xh, 8u), 2, haar).value();
    const keel::f64 levs[2] = {1.0, 2.0};
    auto wns = stem::wavelet::wnoisest_levels(wdec.c.as_ref(), wdec.l.as_ref(),
                                              keel::ArrayRef<keel::f64>(levs, 2u));
    check(wns.is_ok() && wns->size() == 2u, "wnoisest_levels");

    // swt_packed / iswt_swc / iswt_ad (including U8 quantization)
    keel::f64 x16[16]{};
    for (keel::usize i = 0u; i < 16u; ++i) x16[i] = keel::as<keel::f64>(i + 1u);
    auto sp = stem::wavelet::swt_packed(keel::ArrayRef<keel::f64>(x16, 16u), 2, haar.lo_d, haar.hi_d);
    check(sp.is_ok() && sp->levels == 2u && sp->length == 16u, "swt_packed");
    auto iswc = stem::wavelet::iswt_swc(sp->view(), haar.lo_r, haar.hi_r);
    check(iswc.is_ok() && iswc->size() == 16u, "iswt_swc");
    for (keel::usize i = 0u; i < 16u; ++i) check_near(iswc.value()[i], x16[i], 1e-11, "iswt_swc rt");

    // scal2frq & all_finite
    const keel::f64 sc[2] = {2.0, 4.0};
    check(stem::wavelet::all_finite(keel::ArrayRef<keel::f64>(sc, 2u)), "all_finite");
    auto s2f = stem::wavelet::scal2frq(keel::ArrayRef<keel::f64>(sc, 2u), "db4", 0.5);
    check(s2f.is_ok() && s2f->size() == 2u, "scal2frq");
    check_near(s2f.value()[0], 5.0 / 7.0, 1e-12, "scal2frq[0]");

    // ddencmp_threshold (denoise & compress branches)
    const keel::f64 med = keel::kInvSqrt2;
    check_near(stem::wavelet::ddencmp_threshold(true, 8u, med), 2.137919772574, 1e-9, "ddencmp_threshold den n=8");
    check_near(stem::wavelet::ddencmp_threshold(true, 5u, med), 1.880854323469, 1e-9, "ddencmp_threshold den n=5");
    check_near(stem::wavelet::ddencmp_threshold(false, 8u, med), med, 1e-15, "ddencmp_threshold cmp n=8");
    check_near(stem::wavelet::ddencmp_threshold(true, 1u, med), 0.0, 1e-15, "ddencmp_threshold den n=1");
    check_near(stem::wavelet::ddencmp_threshold(true, 0u, med), 0.0, 1e-15, "ddencmp_threshold den n=0");
}

} // namespace

int main(int argc, char** argv) {
    if (argc >= 3 && keel::StringRef(argv[1]) == "--dump-ref") {
        return dump_reference(keel::StringRef(argv[2]));
    }

    test_filters_and_dwt_roundtrip();
    test_dwt2_and_modwt_roundtrip();
    test_swt_denoise_entropy();
    test_multilevel_haar_dyad();
    test_shapes_centfrq_cwt();
    test_wextend();
    test_2d_dyad_and_wextend2d();
    test_stage3b_added_kernels();

    if (g_failures == 0) {
        keel::println("ALL stem::wavelet TESTS PASSED");
        return 0;
    }
    keel::eprintln("%d FAILURE(S)", g_failures);
    return 1;
}
