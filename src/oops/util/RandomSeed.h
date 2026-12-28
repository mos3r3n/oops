/*
 * (C) Copyright 2026 UCAR.
 *
 * This software is licensed under the terms of the Apache Licence Version 2.0
 * which can be obtained at http://www.apache.org/licenses/LICENSE-2.0.
 */

#ifndef OOPS_UTIL_RANDOMSEED_H_
#define OOPS_UTIL_RANDOMSEED_H_

#include <cstdint>
#include <boost/random/mersenne_twister.hpp>

namespace util {

namespace random_detail {
/// A shared generator and whether it has been seeded (first use seeds it as before)
struct GeneratorSlot {
  boost::random::mt19937 generator;
  bool seeded = false;
};
/// The generators of util::NormalDistribution<double>, <float> and util::NormalDistributionField,
/// defined once in liboops so that every library (SABER, the models) shares them
GeneratorSlot & normalDistributionDouble();
GeneratorSlot & normalDistributionFloat();
GeneratorSlot & normalDistributionField();
}  // namespace random_detail

/// \brief Seeds the shared generators of util::NormalDistribution (float, double) and
/// util::NormalDistributionField for the lifetime of the object, and restores them afterwards
/// (later random numbers are as if this had not happened).
///
/// Each MPI task (world rank) and each generator gets its own stream, from std::seed_seq of
/// (\p seed, rank, generator), the same with any compiler. Covers the random numbers of
/// SABER's randomization and of models drawing with these classes (L95); not those of a model's
/// own generator (e.g. Fortran random_number).
class ScopedRandomSeed {
 public:
  explicit ScopedRandomSeed(std::uint64_t seed);
  ~ScopedRandomSeed();
  ScopedRandomSeed(const ScopedRandomSeed &) = delete;
  ScopedRandomSeed & operator=(const ScopedRandomSeed &) = delete;

 private:
  random_detail::GeneratorSlot saved_[3];
};

}  // namespace util

#endif  // OOPS_UTIL_RANDOMSEED_H_
