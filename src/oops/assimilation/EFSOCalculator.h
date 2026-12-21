/*
 * (C) Copyright 2026 UCAR.
 *
 * This software is licensed under the terms of the Apache Licence Version 2.0
 * which can be obtained at http://www.apache.org/licenses/LICENSE-2.0.
 */

#ifndef OOPS_ASSIMILATION_EFSOCALCULATOR_H_
#define OOPS_ASSIMILATION_EFSOCALCULATOR_H_

#include <Eigen/Dense>

#include <cstddef>
#include <iomanip>
#include <limits>
#include <sstream>
#include <string>
#include <utility>
#include <vector>

#include "eckit/config/Configuration.h"
#include "eckit/config/LocalConfiguration.h"
#include "eckit/exception/Exceptions.h"
#include "eckit/mpi/Comm.h"

#include "oops/base/Departures.h"
#include "oops/base/ObsSpaces.h"
#include "oops/util/Logger.h"

namespace oops {

/**
 * @brief Observation impacts of ensemble forecast sensitivity to observations (EFSO).
 *
 * Collects, for every assimilated observation, its contribution to the change of a
 * forecast-error norm, split into terms (e.g. kinetic, potential and moist energy).
 * It follows DFSCalculator: the local ensemble solver calls accumulate() at every grid
 * point with the contributions of the local observations, and the sums are saved per
 * observation in the obs space ("<prefix>_<term>" groups) and summarised per obs type.
 *
 * Unlike DFS, contributions are SUMMED over grid points: the impact of an observation
 * is the sum over the grid points it updates (Kalnay et al. 2012, eq. 10).
 *
 * Parallel runs: every task loops over its own grid points, so the sums are completed
 * with an MPI allreduce over the geometry communicator. That needs every task to hold
 * every observation in the same order ("obs distribution: InefficientDistribution");
 * finalize() checks the observation counts and refuses anything else.
 *
 * References:
 *  Kalnay, E., Ota, Y., Miyoshi, T., & Liu, J. (2012). A simpler formulation of forecast
 *  sensitivity to observations: application to ensemble Kalman filters. Tellus A, 64, 18462.
 */
template <typename OBS>
class EFSOCalculator {
 public:
  using index_t     = Eigen::Index;
  using Departures_ = oops::Departures<OBS>;
  using ObsSpaces_  = oops::ObsSpaces<OBS>;

  struct BlockStat {
    std::string label;
    std::size_t nobs{0};
    std::vector<double> total;      ///< per term
    double beneficial{std::numeric_limits<double>::quiet_NaN()};   ///< % with total impact < 0
  };

  EFSOCalculator(std::size_t nobs, std::vector<std::string> terms)
      : terms_(std::move(terms)),
        impact_(Eigen::MatrixXd::Zero(static_cast<index_t>(nobs),
                                      static_cast<index_t>(terms_.size()))) {}

  const std::vector<std::string> & terms() const {return terms_;}

  /// Adds the contributions (nloc x nterm) of the local observations of one grid point.
  void accumulate(const Departures_ & omb, const Departures_ & locvector,
                  const Eigen::Ref<const Eigen::MatrixXd> & contribution) {
    if (contribution.rows() == 0) return;
    ASSERT(contribution.cols() == impact_.cols());
    const auto gid_blocks = omb.maskAndSerialIndices(locvector);
    const auto & block_off = blockOffsets(omb);
    index_t j = 0;
    for (std::size_t b = 0; b < gid_blocks.size(); ++b) {
      for (const std::size_t g_local : gid_blocks[b]) {
        impact_.row(static_cast<index_t>(block_off[b] + g_local)) += contribution.row(j);
        ++j;
      }
    }
    ASSERT(j == contribution.rows());
  }

  /// Completes the sums over the grid points of all tasks.
  void finalize(const eckit::mpi::Comm & comm) {
    if (comm.size() > 1) {
      std::size_t nobs = static_cast<std::size_t>(impact_.rows());
      std::size_t nmin = nobs, nmax = nobs;
      comm.allReduceInPlace(nmin, eckit::mpi::min());
      comm.allReduceInPlace(nmax, eckit::mpi::max());
      if (nmin != nmax) {
        const std::string e = "EFSO with several MPI tasks needs every task to hold all "
                              "observations: set 'obs distribution: {name: "
                              "InefficientDistribution}' for every obs space.";
        Log::error() << e << std::endl;
        throw eckit::NotImplemented(e, Here());
      }
      comm.allReduceInPlace(impact_.data(), static_cast<std::size_t>(impact_.size()),
                            eckit::mpi::sum());
    }
  }

  /// Impact per obs type: total of each term and share of beneficial observations.
  std::vector<BlockStat> computeBlockStats(const Departures_ & omb, const Departures_ & mask,
                                           const eckit::Configuration & observersConf) const {
    const auto gid_blocks = omb.maskAndSerialIndices(mask);
    const auto labels = obsTypes(observersConf);
    const auto & block_off = blockOffsets(omb);
    std::vector<BlockStat> stats;
    for (std::size_t b = 0; b < gid_blocks.size(); ++b) {
      BlockStat s;
      s.label = b < labels.size() ? labels[b] : std::string("Unknown");
      s.nobs = gid_blocks[b].size();
      s.total.assign(terms_.size(), 0.0);
      std::size_t good = 0;
      for (const std::size_t gl : gid_blocks[b]) {
        const index_t gid = static_cast<index_t>(block_off[b] + gl);
        for (std::size_t t = 0; t < terms_.size(); ++t) s.total[t] += impact_(gid, t);
        if (impact_.row(gid).sum() < 0.0) ++good;
      }
      if (s.nobs > 0) s.beneficial = 100.0 * good / static_cast<double>(s.nobs);
      stats.push_back(std::move(s));
    }
    return stats;
  }

  void printBlockStats(const std::vector<BlockStat> & stats) const {
    for (const auto & s : stats) {
      std::ostringstream line;   // own stream: the format flags do not leak into the log
      line << "EFSO " << std::left << std::setw(24) << s.label << " nobs=" << std::right
           << std::setw(8) << s.nobs << std::scientific << std::setprecision(4);
      double total = 0.0;
      for (std::size_t t = 0; t < terms_.size(); ++t) {
        line << " " << terms_[t] << "=" << s.total[t];
        total += s.total[t];
      }
      line << " total=" << total << std::fixed << std::setprecision(1)
           << " beneficial=" << s.beneficial << "%";
      Log::info() << line.str() << std::endl;
    }
  }

  /// Sum of all impacts per term (to compare with the actual change of the norm).
  std::vector<double> totals(const Departures_ & omb, const Departures_ & mask) const {
    std::vector<double> out(terms_.size(), 0.0);
    const auto gid_blocks = omb.maskAndSerialIndices(mask);
    const auto & block_off = blockOffsets(omb);
    for (std::size_t b = 0; b < gid_blocks.size(); ++b) {
      for (const std::size_t gl : gid_blocks[b]) {
        for (std::size_t t = 0; t < terms_.size(); ++t) {
          out[t] += impact_(static_cast<index_t>(block_off[b] + gl), t);
        }
      }
    }
    return out;
  }

  /// Saves "<prefix>_<term>" and "<prefix>_total" in the obs spaces (zero where unused).
  void savePerObservation(const Departures_ & omb, const Departures_ & mask,
                          const ObsSpaces_ & obspaces, const std::string & prefix) const {
    const auto gid_blocks = omb.maskAndSerialIndices(mask);
    const auto & block_off = blockOffsets(omb);
    for (std::size_t t = 0; t <= terms_.size(); ++t) {
      Departures_ out(obspaces);
      for (std::size_t b = 0; b < gid_blocks.size(); ++b) {
        std::vector<double> raw;
        out[b].serialize(raw);
        const auto & inds = out[b].maskAndSerialIndices(mask[b]);
        for (std::size_t k = 0; k < inds.size(); ++k) {
          const index_t g = static_cast<index_t>(block_off[b] + gid_blocks[b][k]);
          raw[inds[k]] = t < terms_.size() ? impact_(g, t) : impact_.row(g).sum();
        }
        std::size_t ind = 0;
        out[b].deserialize(raw, ind);
      }
      out.save(prefix + "_" + (t < terms_.size() ? terms_[t] : std::string("total")));
    }
  }

  const Eigen::MatrixXd & impacts() const {return impact_;}

 private:
  const std::vector<std::size_t> & blockOffsets(const Departures_ & omb) const {
    if (block_off_.size() != omb.size()) {
      block_off_.resize(omb.size());
      std::size_t acc = 0;
      for (std::size_t b = 0; b < omb.size(); ++b) {
        block_off_[b] = acc;
        acc += static_cast<std::size_t>(omb[b].nobs());
      }
    }
    return block_off_;
  }

  static std::vector<std::string> obsTypes(const eckit::Configuration & conf) {
    std::vector<std::string> labels;
    for (const auto & sub : conf.getSubConfigurations()) {
      if (!sub.has("obs space")) continue;
      const eckit::LocalConfiguration obsSpace(sub, "obs space");
      const std::string fallback = "obs space " + std::to_string(labels.size() + 1);
      labels.push_back(obsSpace.getString("name", obsSpace.getString("obs type", fallback)));
    }
    return labels;
  }

  const std::vector<std::string> terms_;
  Eigen::MatrixXd impact_;                       ///< (nobs, nterm), global serial order
  mutable std::vector<std::size_t> block_off_;
};

}  // namespace oops

#endif  // OOPS_ASSIMILATION_EFSOCALCULATOR_H_
