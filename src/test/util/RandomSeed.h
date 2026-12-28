/*
 * (C) Copyright 2026 UCAR.
 *
 * This software is licensed under the terms of the Apache Licence Version 2.0
 * which can be obtained at http://www.apache.org/licenses/LICENSE-2.0.
 */

#ifndef TEST_UTIL_RANDOMSEED_H_
#define TEST_UTIL_RANDOMSEED_H_

#include <string>
#include <vector>

#include "eckit/testing/Test.h"

#include "oops/mpi/mpi.h"
#include "oops/runs/Test.h"
#include "oops/util/Random.h"
#include "oops/util/RandomField.h"
#include "oops/util/RandomSeed.h"

namespace test {

namespace randomseed {
std::vector<double> draws(const size_t n) {
  util::NormalDistribution<double> x(n, 0.0, 1.0, 11);
  std::vector<double> v;
  for (size_t j = 0; j < n; ++j) v.push_back(x[j]);
  util::NormalDistribution<float> y(n, 0.0, 1.0, 13);
  for (size_t j = 0; j < n; ++j) v.push_back(y[j]);
  util::NormalDistributionField z(n, 0.0, 1.0);
  for (size_t j = 0; j < n; ++j) v.push_back(z[j]);
  return v;
}
}  // namespace randomseed

CASE("util/RandomSeed/restoresGenerators") {
  namespace rd = util::random_detail;
  randomseed::draws(5);   // the generators are in use
  const rd::GeneratorSlot s0 = rd::normalDistributionDouble();
  const rd::GeneratorSlot s1 = rd::normalDistributionFloat();
  const rd::GeneratorSlot s2 = rd::normalDistributionField();
  const std::vector<double> expected = randomseed::draws(7);   // continuation without a scope
  rd::normalDistributionDouble() = s0;
  rd::normalDistributionFloat() = s1;
  rd::normalDistributionField() = s2;
  {
    util::ScopedRandomSeed scoped(2010010200);
    randomseed::draws(100);
  }
  EXPECT(randomseed::draws(7) == expected);   // as if the scope had not been there
}

CASE("util/RandomSeed/unseededStaysUnseeded") {
  namespace rd = util::random_detail;
  rd::GeneratorSlot fresh;
  const rd::GeneratorSlot saved = rd::normalDistributionDouble();
  rd::normalDistributionDouble() = fresh;
  {
    util::ScopedRandomSeed scoped(5);
    EXPECT(rd::normalDistributionDouble().seeded);
  }
  EXPECT(!rd::normalDistributionDouble().seeded);
  // first use seeds with its own seed, as before this class existed
  util::NormalDistribution<double> a(4, 0.0, 1.0, 3);
  rd::normalDistributionDouble() = fresh;
  util::NormalDistribution<double> b(4, 0.0, 1.0, 3, true);
  for (size_t j = 0; j < 4; ++j) EXPECT(a[j] == b[j]);
  rd::normalDistributionDouble() = saved;
}

CASE("util/RandomSeed/reproducibleAndDistinct") {
  std::vector<double> a, b, c;
  {
    util::ScopedRandomSeed scoped(42);
    a = randomseed::draws(10);
  }
  randomseed::draws(3);   // whatever happened in between
  {
    util::ScopedRandomSeed scoped(42);
    b = randomseed::draws(10);
  }
  {
    util::ScopedRandomSeed scoped(43);
    c = randomseed::draws(10);
  }
  EXPECT(a == b);
  EXPECT(a != c);
  // every task its own stream
  const eckit::mpi::Comm & comm = oops::mpi::world();
  std::vector<double> first(comm.size());
  comm.allGather(a[0], first.begin(), first.end());
  for (size_t p = 0; p < first.size(); ++p) {
    for (size_t q = p + 1; q < first.size(); ++q) EXPECT(first[p] != first[q]);
  }
  // the seeded field draws do not depend on, or change, the shared generator
  util::NormalDistributionField f1(5, 0.0, 1.0, 9);
  const std::vector<double> next = randomseed::draws(2);
  util::NormalDistributionField f2(5, 0.0, 1.0, 9);
  for (size_t j = 0; j < 5; ++j) EXPECT(f1[j] == f2[j]);
  EXPECT(next.size() == 6);
}

class RandomSeed : public oops::Test {
 public:
  using oops::Test::Test;
 private:
  std::string testid() const override {return "test::RandomSeed";}
  void register_tests() const override {}
  void clear() const override {}
};

}  // namespace test

#endif  // TEST_UTIL_RANDOMSEED_H_
