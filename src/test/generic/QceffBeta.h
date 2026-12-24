/*
 * (C) Copyright 2026-2026 UCAR.
 *
 * This software is licensed under the terms of the Apache Licence Version 2.0
 * which can be obtained at http://www.apache.org/licenses/LICENSE-2.0.
 */

#ifndef TEST_GENERIC_QCEFFBETA_H_
#define TEST_GENERIC_QCEFFBETA_H_

#include <algorithm>
#include <cmath>
#include <string>
#include <vector>

#define ECKIT_TESTING_SELF_REGISTER_CASES 0

#include "eckit/config/LocalConfiguration.h"
#include "eckit/testing/Test.h"

#include "oops/../test/TestEnvironment.h"
#include "oops/generic/qceff/Beta.h"
#include "oops/generic/qceff/QuantileConservingUpdate.h"
#include "oops/runs/Test.h"
#include "oops/util/Expect.h"
#include "oops/util/Logger.h"

namespace test {

namespace qb = oops::qceff;

inline bool relClose(const double a, const double b, const double tol) {
  return std::abs(a - b) <= tol * std::max(std::abs(b), 1.0e-300);
}

// -----------------------------------------------------------------------------
/// Moments fit, CDF, probits and their inverse against DART
void testAgainstDART() {
  const eckit::LocalConfiguration conf(::test::TestEnvironment::config());
  const double tol = conf.getDouble("tolerance");
  for (const eckit::LocalConfiguration & e : conf.getSubConfigurations("ensembles")) {
    const std::vector<double> x = e.getDoubleVector("members");
    double a, b;
    EXPECT(qb::betaFit(x.data(), x.size(), a, b));
    EXPECT(relClose(a, e.getDouble("alpha"), tol));
    EXPECT(relClose(b, e.getDouble("beta"), tol));
    qb::BoundedTransform T;
    EXPECT(T.fit(qb::BoundedTransform::Kind::Beta, x.data(), x.size(), 0.0, 1.0));
    EXPECT(!T.fellBack());
    const std::vector<double> q = e.getDoubleVector("quantiles");
    const std::vector<double> z = e.getDoubleVector("probits");
    for (size_t i = 0; i < x.size(); ++i) {
      EXPECT(relClose(qb::betaCdf(x[i], a, b), q[i], tol));
      EXPECT(relClose(T.probit(x[i]), z[i], 1.e-10));
      // back to the member (DART's inverse misses some: alpha < 1, lower tail)
      EXPECT(relClose(T.value(T.probit(x[i])), x[i], 1.e-10));
    }
  }
  for (const eckit::LocalConfiguration & c : conf.getSubConfigurations("cdf")) {
    EXPECT(relClose(qb::betaCdf(c.getDouble("t"), c.getDouble("alpha"), c.getDouble("beta")),
                    c.getDouble("cdf"), tol));
  }
  size_t ndart = 0;
  for (const eckit::LocalConfiguration & c : conf.getSubConfigurations("inverse cdf")) {
    const double a = c.getDouble("alpha"), b = c.getDouble("beta"), q = c.getDouble("q");
    const double t = qb::betaInvCdf(q, a, b);
    oops::Log::info() << "inverse beta(" << a << ", " << b << ") at " << q << ": " << t
                      << std::endl;
    EXPECT(t >= 0.0 && t <= 1.0);
    // residual (from the upper side near 1), within what one ulp of t allows (near t = 1 the
    // spacing of doubles limits 1 - t, e.g. 1 - t = 2.5e-14 to about 0.5 %)
    const double res = q <= 0.5 ? std::abs(qb::betaCdf(t, a, b) - q)
                                : std::abs(qb::betaSf(t, a, b) - (1.0 - q));
    const double tn = q <= 0.5 ? std::nextafter(t, 1.0) : std::nextafter(t, 0.0);
    const double ulp = std::abs(qb::betaCdf(tn, a, b) - qb::betaCdf(t, a, b));
    EXPECT(res <= std::max(1.e-10 * std::min(q, 1.0 - q), 2.0 * ulp));
    if (c.has("dart t")) {
      EXPECT(relClose(t, c.getDouble("dart t"), 1.e-8));
      ++ndart;
    }
  }
  EXPECT(ndart > 0);
}

// -----------------------------------------------------------------------------
/// Uniform prior: the posterior is the normal likelihood truncated to the bounds, known in
/// closed form; the members keep their prior quantile t
void testUniformUpdate() {
  const double lower = 2.0, upper = 6.0, yo = 4.7, r = 0.8;
  const std::vector<double> yb = {2.2, 2.9, 3.5, 4.1, 4.4, 5.3, 5.9};
  std::vector<double> ya;
  qb::Distribution d;
  d.prior = qb::Prior::Uniform;
  d.hasBound = true;
  d.bound = lower;
  d.upperBound = upper;
  EXPECT(qb::update(yb, yo, r, d, ya, 4000) == qb::Status::Updated);
  const double s = std::sqrt(r);
  const double pa = qb::detail::normCdf((lower - yo) / s);
  const double pb = qb::detail::normCdf((upper - yo) / s);
  for (size_t i = 0; i < yb.size(); ++i) {
    const double q = (yb[i] - lower) / (upper - lower);
    const double exact = yo + s * qb::detail::normInv(pa + q * (pb - pa));
    oops::Log::info() << "uniform prior: " << yb[i] << " -> " << ya[i] << " (exact " << exact
                      << ")" << std::endl;
    EXPECT(std::abs(ya[i] - exact) < 1.e-4 * (upper - lower));
  }
}

// -----------------------------------------------------------------------------
/// Beta prior: against the quantiles of the posterior integrated independently (Simpson in
/// t on a fine grid; alpha, beta > 1, so the density is regular); members stay in the bounds
void testBetaUpdate() {
  const std::vector<double> yb = {0.12, 0.35, 0.41, 0.58, 0.77};
  const double yo = 0.3, r = 0.02;
  double a, b;
  EXPECT(qb::betaFit(yb.data(), yb.size(), a, b));
  EXPECT(a > 1.0 && b > 1.0);
  qb::Distribution d;
  d.prior = qb::Prior::Beta;
  d.hasBound = true;
  d.bound = 0.0;
  d.upperBound = 1.0;
  std::vector<double> ya;
  EXPECT(qb::update(yb, yo, r, d, ya, 4000) == qb::Status::Updated);
  // reference posterior CDF on a fine grid
  const size_t m = 200000;
  std::vector<double> tg(m + 1), cp(m + 1, 0.0), cq(m + 1, 0.0);
  auto fp = [&](const double t) {return std::pow(t, a - 1.0) * std::pow(1.0 - t, b - 1.0);};
  auto fq = [&](const double t) {return fp(t) * std::exp(-0.5 * (t - yo) * (t - yo) / r);};
  for (size_t j = 0; j <= m; ++j) tg[j] = static_cast<double>(j) / m;
  for (size_t j = 1; j <= m; ++j) {
    const double t0 = tg[j - 1], t1 = tg[j], tm = 0.5 * (t0 + t1);
    cp[j] = cp[j - 1] + (t1 - t0) / 6.0 * (fp(t0) + 4.0 * fp(tm) + fp(t1));
    cq[j] = cq[j - 1] + (t1 - t0) / 6.0 * (fq(t0) + 4.0 * fq(tm) + fq(t1));
  }
  for (size_t i = 0; i < yb.size(); ++i) {
    const double q = qb::detail::cdfAt(tg, cp, yb[i]);
    const double ref = qb::detail::inverseCdf(tg, cq, q);
    oops::Log::info() << "beta prior: " << yb[i] << " -> " << ya[i] << " (reference " << ref
                      << ")" << std::endl;
    EXPECT(std::abs(ya[i] - ref) < 1.e-4);
    EXPECT(ya[i] > 0.0 && ya[i] < 1.0);
  }
  // an observation outside the bounds: the members stay inside
  EXPECT(qb::update(yb, 1.4, 0.01, d, ya, 2000) == qb::Status::Updated);
  for (const double y : ya) EXPECT(y > 0.0 && y < 1.0);
  // moments that admit no beta (variance >= mean (1 - mean)): uniform, reported as fallback
  const std::vector<double> wide = {0.0, 0.0, 1.0, 1.0};
  EXPECT(qb::update(wide, 0.5, 0.1, d, ya, 2000) == qb::Status::Fallback);
  for (const double y : ya) EXPECT(y >= 0.0 && y <= 1.0);
  // a very large observation error leaves the members nearly unchanged
  EXPECT(qb::update(yb, yo, 1.e8, d, ya, 4000) == qb::Status::Updated);
  for (size_t i = 0; i < yb.size(); ++i) EXPECT(std::abs(ya[i] - yb[i]) < 1.e-4);
}

// -----------------------------------------------------------------------------
/// Bounds other than [0, 1]: the transform of x on [l, u] is that of (x - l) / (u - l)
void testScaledBounds() {
  const std::vector<double> t = {0.12, 0.35, 0.41, 0.58, 0.77};
  std::vector<double> x(t.size());
  for (size_t i = 0; i < t.size(); ++i) x[i] = -3.0 + 8.0 * t[i];
  qb::BoundedTransform T01, T;
  EXPECT(T01.fit(qb::BoundedTransform::Kind::Beta, t.data(), t.size(), 0.0, 1.0));
  EXPECT(T.fit(qb::BoundedTransform::Kind::Beta, x.data(), x.size(), -3.0, 5.0));
  for (size_t i = 0; i < t.size(); ++i) {
    EXPECT(relClose(T.probit(x[i]), T01.probit(t[i]), 1.e-12));
    EXPECT(relClose(T.value(T.probit(x[i])), x[i], 1.e-10));
  }
  EXPECT(T.value(-40.0) >= -3.0);
  EXPECT(T.value(40.0) <= 5.0);
}

// -----------------------------------------------------------------------------

class QceffBeta : public oops::Test {
 public:
  QceffBeta() {}
  virtual ~QceffBeta() {}

 private:
  std::string testid() const override {return "test::QceffBeta";}

  void register_tests() const override {
    std::vector<eckit::testing::Test>& ts = eckit::testing::specification();
    ts.emplace_back(CASE("generic/QceffBeta/againstDART") { testAgainstDART(); });
    ts.emplace_back(CASE("generic/QceffBeta/uniformUpdate") { testUniformUpdate(); });
    ts.emplace_back(CASE("generic/QceffBeta/betaUpdate") { testBetaUpdate(); });
    ts.emplace_back(CASE("generic/QceffBeta/scaledBounds") { testScaledBounds(); });
  }

  void clear() const override {}
};

}  // namespace test

#endif  // TEST_GENERIC_QCEFFBETA_H_
