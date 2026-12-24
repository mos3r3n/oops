/*
 * (C) Copyright 2026-2026 UCAR.
 *
 * This software is licensed under the terms of the Apache Licence Version 2.0
 * which can be obtained at http://www.apache.org/licenses/LICENSE-2.0.
 */

#ifndef TEST_GENERIC_ADAPTIVEINFLATION_H_
#define TEST_GENERIC_ADAPTIVEINFLATION_H_

#include <algorithm>
#include <cmath>
#include <string>
#include <vector>

#define ECKIT_TESTING_SELF_REGISTER_CASES 0

#include "eckit/config/LocalConfiguration.h"
#include "eckit/testing/Test.h"

#include "oops/../test/TestEnvironment.h"
#include "oops/assimilation/AdaptiveInflation.h"
#include "oops/runs/Test.h"
#include "oops/util/Expect.h"
#include "oops/util/Logger.h"

namespace test {

// -----------------------------------------------------------------------------
/// The inflation update of one state value by one observation against DART
/// (update_varying_state_space_inflation, prior inflation, Anderson 2009 and El Gharamti 2018)
void testInflationAgainstDART() {
  const eckit::LocalConfiguration conf(::test::TestEnvironment::config());
  const double tol = conf.getDouble("tolerance");
  size_t n = 0;
  for (const eckit::LocalConfiguration & c : conf.getSubConfigurations("cases")) {
    oops::inflation::Settings s;
    s.enhanced = c.getInt("enhanced") == 1;
    s.lowerBound = c.getDouble("lower bound");
    s.upperBound = c.getDouble("upper bound");
    s.sdLowerBound = c.getDouble("sd lower bound");
    double lm = c.getDouble("mean"), ls = c.getDouble("sd");
    oops::inflation::updateVarying(s, lm, ls, c.getDouble("base"), c.getDouble("obs mean"),
                                   c.getDouble("obs var"), c.getDouble("obs"),
                                   c.getDouble("obs error var"), c.getInt("nens"),
                                   c.getDouble("loc"), c.getDouble("correl"));
    const double em = c.getDouble("new mean"), es = c.getDouble("new sd");
    oops::Log::info() << "case " << n << (s.enhanced ? " enhanced" : " anderson") << ": mean "
                      << lm << " (DART " << em << "), sd " << ls << " (DART " << es << ")"
                      << std::endl;
    EXPECT(std::abs(lm - em) <= tol * std::abs(em));
    EXPECT(std::abs(ls - es) <= tol * std::abs(es) + 1.0e-300);
    ++n;
  }
  EXPECT(n > 0);
}

// -----------------------------------------------------------------------------
/// Large innovations raise the inflation, small ones lower it; no effect without correlation
void testInflationProperties() {
  for (const bool enhanced : {false, true}) {
    oops::inflation::Settings s;
    s.enhanced = enhanced;
    s.lowerBound = 0.0;
    // innovation 3 sd of the expected spread: lambda grows, its sd does not
    double lm = 1.2, ls = 0.5;
    oops::inflation::updateVarying(s, lm, ls, 1.2, 0.0, 1.0, 3.0 * std::sqrt(1.5), 0.5, 40,
                                   1.0, 1.0);
    EXPECT(lm > 1.2);
    EXPECT(ls <= 0.5 * s.sdMaxChange);
    // large innovations (up to 15 sd): lambda grows (DART El Gharamti: to the lower bound from
    // 7 sd); far larger ones underflow the likelihood and leave lambda unchanged (as DART)
    for (const double d : {5.0, 10.0, 20.0}) {
      s.lowerBound = 1.0;
      lm = 1.25;
      ls = 0.5;
      oops::inflation::updateVarying(s, lm, ls, 1.25, 0.0, 1.0, d, 0.5, 40, 1.0, 1.0);
      oops::Log::info() << (enhanced ? "enhanced" : "anderson") << " innovation " << d
                        << ": lambda 1.25 -> " << lm << std::endl;
      EXPECT(lm > 1.6);
    }
    s.lowerBound = 0.0;
    // no innovation: lambda shrinks
    lm = 1.2;
    ls = 0.5;
    oops::inflation::updateVarying(s, lm, ls, 1.2, 0.0, 1.0, 0.0, 0.5, 40, 1.0, 1.0);
    EXPECT(lm < 1.2);
    // gamma = loc |corr| = 0: only the bounds apply
    lm = 1.2;
    ls = 0.5;
    oops::inflation::updateVarying(s, lm, ls, 1.2, 0.0, 1.0, 10.0, 0.5, 40, 0.0, 1.0);
    EXPECT(lm == 1.2 && ls == 0.5);
    oops::inflation::updateVarying(s, lm, ls, 1.2, 0.0, 1.0, 10.0, 0.5, 40, 1.0, 0.0);
    EXPECT(lm == 1.2 && ls == 0.5);
    // the bounds
    s.lowerBound = 1.0;
    lm = 1.01;
    ls = 0.5;
    oops::inflation::updateVarying(s, lm, ls, 1.01, 0.0, 1.0, 0.0, 0.5, 40, 1.0, 1.0);
    EXPECT(lm == 1.0);
    s.upperBound = 1.3;
    lm = 1.25;
    oops::inflation::updateVarying(s, lm, ls, 1.25, 0.0, 1.0, 20.0, 0.5, 40, 1.0, 1.0);
    EXPECT(lm == 1.3);
  }
}

// -----------------------------------------------------------------------------

class AdaptiveInflation : public oops::Test {
 public:
  AdaptiveInflation() {}
  virtual ~AdaptiveInflation() {}

 private:
  std::string testid() const override {return "test::AdaptiveInflation";}

  void register_tests() const override {
    std::vector<eckit::testing::Test>& ts = eckit::testing::specification();
    ts.emplace_back(CASE("generic/AdaptiveInflation/againstDART")
      { testInflationAgainstDART(); });
    ts.emplace_back(CASE("generic/AdaptiveInflation/properties")
      { testInflationProperties(); });
  }

  void clear() const override {}
};

}  // namespace test

#endif  // TEST_GENERIC_ADAPTIVEINFLATION_H_
