/*
 * (C) Crown Copyright 2025, the Met Office.
 *
 * This software is licensed under the terms of the Apache Licence Version 2.0
 * which can be obtained at http://www.apache.org/licenses/LICENSE-2.0.
 */

#include "oops/assimilation/SubensembleSplitter.h"

#include <algorithm>
#include <cstdint>
#include <numeric>
#include <random>
#include <utility>

#include "eckit/exception/Exceptions.h"

#include "oops/util/Logger.h"

namespace oops {

namespace {

// Portable shuffle of a sequence with seed \p seed.
// std::default_random_engine, std::uniform_int_distribution and std::shuffle are
// implementation-defined: from the same seed libstdc++ (GCC) and libc++ (Clang) give
// different permutations, so the random subensembles differed between platforms. This is
// the libstdc++ algorithm, spelled out (engine minstd_rand0, its default_random_engine, fully
// specified by the standard; uniform integers by rejection and division; Fisher-Yates
// drawing two swap positions at a time when n^2 fits in the engine's range), so GCC builds
// keep the subensembles they had and every platform now gets the same ones.
class PortableShuffle {
 public:
  explicit PortableShuffle(const size_t seed)
    : rng_(static_cast<std::uint_fast32_t>(seed % 2147483647u)) {}
  // (a seed of 0 mod 2^31-1 gives the default state 1, as minstd_rand0::seed does)

  template <typename T>
  void operator()(std::vector<T> & v) {
    const std::uint64_t n = v.size();
    if (n == 0) return;
    if (range_ / n >= n) {
      std::uint64_t i = 1;
      if (n % 2 == 0) {
        std::swap(v[i], v[uniform(1)]);
        ++i;
      }
      while (i != n) {
        const std::uint64_t b0 = i + 1;
        const std::uint64_t b1 = b0 + 1;
        const std::uint64_t x = uniform(b0 * b1 - 1);
        std::swap(v[i], v[x / b1]);
        ++i;
        std::swap(v[i], v[x % b1]);
        ++i;
      }
    } else {
      for (std::uint64_t i = 1; i != n; ++i) std::swap(v[i], v[uniform(i)]);
    }
  }

 private:
  /// Uniform integer in [0, b]
  std::uint64_t uniform(const std::uint64_t b) {
    const std::uint64_t erange = b + 1;
    const std::uint64_t scaling = range_ / erange;
    const std::uint64_t past = erange * scaling;
    std::uint64_t r;
    do {
      r = static_cast<std::uint64_t>(rng_()) - std::minstd_rand0::min();
    } while (r >= past);
    return r / scaling;
  }

  std::minstd_rand0 rng_;
  static constexpr std::uint64_t range_ = std::minstd_rand0::max() - std::minstd_rand0::min();
};

}  // namespace

// -----------------------------------------------------------------------------

SubensembleSplitter::SubensembleSplitter(const size_t nens,
                                         const eckit::LocalConfiguration & config)
    : nens_(nens), neig_(1)
{
    ctorHelper(config);
}

// -----------------------------------------------------------------------------

SubensembleSplitter::SubensembleSplitter(const size_t nens, const size_t neig,
                                         const eckit::LocalConfiguration & config)
    : nens_(nens), neig_(neig)
{
    ctorHelper(config);
}

// -----------------------------------------------------------------------------
void SubensembleSplitter::ctorHelper(const eckit::LocalConfiguration & config) {
    // Reading from config
    nsubens_ = config.getUnsigned("number of subensembles");
    splittingMethod_ = config.getString("splitting method", "Contiguous");
    seed_ = config.getUnsigned("random seed", 0);

    // Validation
    if ((nsubens_ < 2) || (nsubens_ > nens_)) {
      oops::Log::error() << "nsubens = " << nsubens_
                         << " out of bounds, must be in the closed interval [2, "
                         << nens_ << "]\n";
      throw eckit::BadParameter("nsubens out of bounds, must be in the closed interval [2, nens]");
    }
    if (nens_ % nsubens_ != 0) {
      oops::Log::error() << "nens = " << nens_
                         << " not divisible by nsubens = "
                         << nsubens_ << "\n";
      throw eckit::BadParameter("nens not divisible by nsubens");
    }
    if (neig_ < 1) {
      oops::Log::error() << "neig cannot be less than 1"
                         << " but was found to be " << neig_ << "\n";
      throw eckit::BadParameter("neig cannot be less than 1");
    }

    // Private variable initialisation
    subens_.resize(nens_);
    subsize_ = nens_/nsubens_;
}

// -----------------------------------------------------------------------------

void SubensembleSplitter::split() {
  std::vector<size_t> indices(nens_);
  std::iota(indices.begin(), indices.end(), 0);
  if (splittingMethod_ == "Contiguous") {
    contiguousPartition(indices);
  } else if (splittingMethod_ == "Random") {
    PortableShuffle shuffle(seed_);
    shuffle(indices);
    contiguousPartition(indices);
  } else {
    oops::Log::error() << "Splitting method '" << splittingMethod_ << "' not implemented\n";
    throw eckit::BadParameter("Splitting method not implemented");
  }
}

// -----------------------------------------------------------------------------

void SubensembleSplitter::contiguousPartition(const std::vector<size_t> & indices) {
  for (size_t subens = 0; subens < nsubens_; ++subens) {
    const size_t loop_start = subens*subsize_;
    const size_t loop_end = (subens+1)*subsize_;
    for (size_t part = loop_start; part < loop_end; ++part) {
      const size_t index = indices[part];
      subens_[index] = subens;
    }
  }
}

// -----------------------------------------------------------------------------

const std::tuple<Eigen::SparseMatrix<float>, Eigen::SparseMatrix<float>, std::vector<size_t>>
      SubensembleSplitter::getProjectionMatrices(const size_t xclsub, const bool modulated) {
  // Validating excluded subensemble
  if ((xclsub < 0) || (xclsub >= nsubens_)) {
    oops::Log::error() << "Excluded subensemble " << xclsub
                       << " is not in the valid interval [0, "
                       << nsubens_ << ")\n";
    throw eckit::BadValue("Excluded subensemble is not in "
                          "the valid interval [0, nsubens)");
  }

  // Setting up matrix sizes
  size_t neig;
  if (modulated) {
    neig = neig_;
  } else {
    neig = 1;
  }
  const size_t nmat = nens_*neig;
  const size_t nhat = nmat - subsize_*neig;
  Eigen::SparseMatrix<float> excludedProjection(nmat, nhat);
  Eigen::SparseMatrix<float> includedProjection(nens_, nens_);
  std::vector<size_t> excludedMembers;

  // Building projection matrix
  std::vector<Eigen::Triplet<float>> coeffsExP;
  std::vector<Eigen::Triplet<float>> coeffsInP;
  size_t col = 0;
  for (size_t iens = 0; iens < nens_; ++iens) {
    const bool isExcluded = (subens_[iens] == xclsub);
    if (!isExcluded) {
      for (size_t ieig = 0; ieig < neig; ++ieig) {
          const size_t row = iens*neig + ieig;
          coeffsExP.emplace_back(Eigen::Triplet<float>(row, col, 1.0f));
          ++col;
      }
    } else {
      coeffsInP.emplace_back(Eigen::Triplet<float>(iens, iens, 1.0f));
      excludedMembers.emplace_back(iens);
    }
  }
  excludedProjection.setFromTriplets(coeffsExP.begin(), coeffsExP.end());
  includedProjection.setFromTriplets(coeffsInP.begin(), coeffsInP.end());
  excludedMembers.shrink_to_fit();
  return std::make_tuple(excludedProjection, includedProjection, excludedMembers);
}

// -----------------------------------------------------------------------------

}  // namespace oops
