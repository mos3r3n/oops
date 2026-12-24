/*
 * (C) Copyright 2026-2026 UCAR.
 *
 * This software is licensed under the terms of the Apache Licence Version 2.0
 * which can be obtained at http://www.apache.org/licenses/LICENSE-2.0.
 */

#ifndef TEST_GENERIC_SAMPLINGERRORCORRECTION_H_
#define TEST_GENERIC_SAMPLINGERRORCORRECTION_H_

#include <cmath>
#include <map>
#include <memory>
#include <string>
#include <vector>

#define ECKIT_TESTING_SELF_REGISTER_CASES 0

#include "eckit/config/LocalConfiguration.h"
#include "eckit/testing/Test.h"

#include "oops/../test/TestEnvironment.h"
#include "oops/generic/qceff/SamplingErrorCorrection.h"
#include "oops/runs/Test.h"
#include "oops/util/Expect.h"
#include "oops/util/Logger.h"

namespace test {

// -----------------------------------------------------------------------------
/// Lookup and corrected regression coefficients against DART's get_correction_from_table
void testAgainstDART() {
  const eckit::LocalConfiguration conf(::test::TestEnvironment::config());
  const std::string table = conf.getString("table file");
  const double reg = conf.getDouble("regression coefficient");
  const double tol = conf.getDouble("tolerance");
  std::map<size_t, std::unique_ptr<oops::qceff::SamplingErrorCorrection>> secs;
  size_t ncases = 0;
  for (const eckit::LocalConfiguration & tc : conf.getSubConfigurations("test cases")) {
    const size_t nens = tc.getUnsigned("ensemble size");
    if (!secs[nens]) secs[nens] = std::make_unique<oops::qceff::SamplingErrorCorrection>(table,
                                                                                         nens);
    const double r = tc.getDouble("sample correlation");
    double expected, alpha;
    secs[nens]->lookup(r, expected, alpha);
    const double corrected = secs[nens]->correct(reg, r);
    oops::Log::info() << "nens " << nens << ", r " << r << ": E[rho|r] " << expected
                      << ", alpha " << alpha << ", regression " << reg << " -> " << corrected
                      << std::endl;
    EXPECT(std::abs(expected - tc.getDouble("expected correlation")) <= tol);
    EXPECT(std::abs(alpha - tc.getDouble("alpha")) <= tol);
    EXPECT(std::abs(corrected - tc.getDouble("corrected")) <= tol);
    ++ncases;
  }
  EXPECT(ncases > 0);
}

// -----------------------------------------------------------------------------
/// Properties: the correction never increases a regression coefficient or changes its sign
void testProperties() {
  const eckit::LocalConfiguration conf(::test::TestEnvironment::config());
  const oops::qceff::SamplingErrorCorrection sec(conf.getString("table file"), 5);
  for (int k = -1000; k <= 1000; ++k) {
    const double r = k / 1000.0;
    const double b = sec.correct(1.0, r);
    EXPECT(b >= 0.0);
    EXPECT(b <= 1.0 + 1.e-12);
  }
}

// -----------------------------------------------------------------------------
/// An ensemble size not in the table is an error
void testMissingSize() {
  const eckit::LocalConfiguration conf(::test::TestEnvironment::config());
  EXPECT_THROWS(oops::qceff::SamplingErrorCorrection(conf.getString("table file"), 11));
  EXPECT_THROWS(oops::qceff::SamplingErrorCorrection("no_such_table.nc", 5));
}

// -----------------------------------------------------------------------------

class SamplingErrorCorrection : public oops::Test {
 public:
  SamplingErrorCorrection() {}
  virtual ~SamplingErrorCorrection() {}

 private:
  std::string testid() const override {return "test::SamplingErrorCorrection";}

  void register_tests() const override {
    std::vector<eckit::testing::Test>& ts = eckit::testing::specification();
    ts.emplace_back(CASE("generic/SamplingErrorCorrection/againstDART")
      { testAgainstDART(); });
    ts.emplace_back(CASE("generic/SamplingErrorCorrection/properties")
      { testProperties(); });
    ts.emplace_back(CASE("generic/SamplingErrorCorrection/missingSize")
      { testMissingSize(); });
  }

  void clear() const override {}
};

}  // namespace test

#endif  // TEST_GENERIC_SAMPLINGERRORCORRECTION_H_
