/*
 * (C) Copyright 2026 UCAR.
 *
 * This software is licensed under the terms of the Apache Licence Version 2.0
 * which can be obtained at http://www.apache.org/licenses/LICENSE-2.0.
 */

#include "oops/util/RandomSeed.h"

#include <random>

#include "oops/mpi/mpi.h"

namespace util {

namespace random_detail {
GeneratorSlot & normalDistributionDouble() {
  static GeneratorSlot slot;
  return slot;
}
GeneratorSlot & normalDistributionFloat() {
  static GeneratorSlot slot;
  return slot;
}
GeneratorSlot & normalDistributionField() {
  static GeneratorSlot slot;
  return slot;
}
}  // namespace random_detail

namespace {
random_detail::GeneratorSlot * slots(int k) {
  switch (k) {
    case 0: return &random_detail::normalDistributionDouble();
    case 1: return &random_detail::normalDistributionFloat();
    default: return &random_detail::normalDistributionField();
  }
}
}  // namespace

ScopedRandomSeed::ScopedRandomSeed(const std::uint64_t seed) {
  const std::uint32_t rank = oops::mpi::world().rank();
  for (int k = 0; k < 3; ++k) {
    random_detail::GeneratorSlot * s = slots(k);
    saved_[k] = *s;
    std::seed_seq seq{static_cast<std::uint32_t>(seed & 0xffffffffULL),
                      static_cast<std::uint32_t>(seed >> 32), rank,
                      static_cast<std::uint32_t>(k)};
    s->generator.seed(seq);
    s->seeded = true;
  }
}

ScopedRandomSeed::~ScopedRandomSeed() {
  for (int k = 0; k < 3; ++k) *slots(k) = saved_[k];
}

}  // namespace util
