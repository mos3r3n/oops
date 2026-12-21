/*
 * (C) Copyright 2026 UCAR.
 *
 * This software is licensed under the terms of the Apache Licence Version 2.0
 * which can be obtained at http://www.apache.org/licenses/LICENSE-2.0.
 */

#ifndef OOPS_ASSIMILATION_EFSOCALCULATOR_H_
#define OOPS_ASSIMILATION_EFSOCALCULATOR_H_

#include <Eigen/Dense>

#include <algorithm>
#include <cstddef>
#include <iomanip>
#include <limits>
#include <sstream>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>

#include "eckit/config/Configuration.h"
#include "eckit/config/LocalConfiguration.h"
#include "eckit/exception/Exceptions.h"
#include "eckit/mpi/Comm.h"

#include "oops/assimilation/EFSOReduction.h"
#include "oops/base/Departures.h"
#include "oops/base/ObsSpaces.h"
#include "oops/util/Logger.h"

namespace oops {


/**
 * @brief Observation impacts of ensemble forecast sensitivity to observations (EFSO).
 *
 * Collects, for every assimilated observation, its contribution to the change of a
 * forecast-error norm, split into terms (e.g. kinetic, potential and moist energy).
 * The local ensemble solver calls accumulate() at every grid point with the contributions of
 * the local observations; the sums are saved per observation in the obs space
 * ("<prefix>_<term>" groups) and summarised per obs type.
 *
 * The impact of an observation is the sum over the grid points it updates (Kalnay et al.
 * 2012, eq. 10). Each task loops over its own grid points and holds its own observations and
 * those of its halo, so the partial sums of one observation are spread over the tasks that
 * hold it. finalize() adds them up on the task that owns the observation (efso::sumToOwners),
 * which works with any observation distribution (Halo, RoundRobin, InefficientDistribution):
 * observations are identified by their location id, which does not depend on the MPI layout.
 * Statistics count each observation once, on its owner, and are summed over the tasks.
 *
 * Obs spaces without location ids (toy models) must hold every observation on every task, in
 * the same order; task 0 then owns them.
 *
 * Rows of the impact matrix follow the serial layout of the local obs vectors (all values,
 * missing included), one block per obs space.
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
  using ObsSpace_   = typename OBS::ObsSpace;

  struct BlockStat {
    std::string label;
    std::size_t nobs{0};
    std::vector<double> total;      ///< per term
    double beneficial{std::numeric_limits<double>::quiet_NaN()};   ///< % with total impact < 0
  };

  EFSOCalculator(const ObsSpaces_ & obspaces, const Departures_ & omb,
                 std::vector<std::string> terms, const eckit::mpi::Comm & comm)
      : terms_(std::move(terms)), comm_(comm) {
    const std::vector<std::size_t> sizes = omb.serialSizes();
    block_off_.assign(sizes.size() + 1, 0);
    for (std::size_t b = 0; b < sizes.size(); ++b) block_off_[b + 1] = block_off_[b] + sizes[b];
    const std::size_t nrow = block_off_.back();
    impact_ = Eigen::MatrixXd::Zero(static_cast<index_t>(nrow),
                                    static_cast<index_t>(terms_.size()));
    keys_.resize(nrow);
    owner_.assign(nrow, false);
    setLayout(obspaces, sizes);
  }

  const std::vector<std::string> & terms() const {return terms_;}

  /// Adds the contributions (nloc x nterm) of the local observations of one grid point, given
  /// by their serial indices per obs space (the order of the contribution rows).
  void accumulate(const std::vector<std::vector<std::size_t>> & idx,
                  const Eigen::Ref<const Eigen::MatrixXd> & contribution) {
    if (contribution.rows() == 0) return;
    ASSERT(contribution.cols() == impact_.cols());
    ASSERT(idx.size() + 1 == block_off_.size());
    index_t j = 0;
    for (std::size_t b = 0; b < idx.size(); ++b) {
      for (const std::size_t g : idx[b]) {
        impact_.row(static_cast<index_t>(block_off_[b] + g)) += contribution.row(j);
        ++j;
      }
    }
    ASSERT(j == contribution.rows());
  }

  /// Completes the sums over the grid points of all tasks, on the owner of each observation.
  void finalize() {
    efso::sumToOwners(comm_, keys_, owner_, impact_);
  }

  /// Impact per obs type: total of each term and share of beneficial observations, over all
  /// tasks (each observation counted once, by its owner).
  std::vector<BlockStat> computeBlockStats(const Departures_ & mask,
                                           const eckit::Configuration & observersConf) const {
    const auto gid_blocks = mask.maskAndSerialIndices(mask);
    const auto labels = obsTypes(observersConf);
    const std::size_t nterm = terms_.size();
    // per block: nobs, good, totals
    std::vector<double> buf(gid_blocks.size() * (2 + nterm), 0.0);
    for (std::size_t b = 0; b < gid_blocks.size(); ++b) {
      double * s = buf.data() + b * (2 + nterm);
      for (const std::size_t gl : gid_blocks[b]) {
        const std::size_t r = block_off_[b] + gl;
        if (!owner_[r]) continue;
        s[0] += 1.0;
        if (impact_.row(static_cast<index_t>(r)).sum() < 0.0) s[1] += 1.0;
        for (std::size_t t = 0; t < nterm; ++t) s[2 + t] += impact_(static_cast<index_t>(r), t);
      }
    }
    comm_.allReduceInPlace(buf.begin(), buf.end(), eckit::mpi::sum());
    std::vector<BlockStat> stats;
    for (std::size_t b = 0; b < gid_blocks.size(); ++b) {
      const double * s = buf.data() + b * (2 + nterm);
      BlockStat st;
      st.label = b < labels.size() ? labels[b] : std::string("Unknown");
      st.nobs = static_cast<std::size_t>(s[0] + 0.5);
      st.total.assign(s + 2, s + 2 + nterm);
      if (st.nobs > 0) st.beneficial = 100.0 * s[1] / s[0];
      stats.push_back(std::move(st));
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

  /// Sum of all impacts per term over all tasks (to compare with the actual change).
  std::vector<double> totals(const Departures_ & mask) const {
    std::vector<double> out(terms_.size(), 0.0);
    const auto gid_blocks = mask.maskAndSerialIndices(mask);
    for (std::size_t b = 0; b < gid_blocks.size(); ++b) {
      for (const std::size_t gl : gid_blocks[b]) {
        const std::size_t r = block_off_[b] + gl;
        if (!owner_[r]) continue;
        for (std::size_t t = 0; t < terms_.size(); ++t) {
          out[t] += impact_(static_cast<index_t>(r), t);
        }
      }
    }
    comm_.allReduceInPlace(out.begin(), out.end(), eckit::mpi::sum());
    return out;
  }

  /// Saves "<prefix>_<term>" and "<prefix>_total" in the obs spaces: the impact of every
  /// assimilated observation on its owner task (the copy the obs space writes), zero for the
  /// others.
  void savePerObservation(const Departures_ & mask, const ObsSpaces_ & obspaces,
                          const std::string & prefix) const {
    const auto gid_blocks = mask.maskAndSerialIndices(mask);
    for (std::size_t t = 0; t <= terms_.size(); ++t) {
      Departures_ out(obspaces);
      for (std::size_t b = 0; b < gid_blocks.size(); ++b) {
        std::vector<double> raw;
        out[b].serialize(raw);
        ASSERT(raw.size() == block_off_[b + 1] - block_off_[b]);
        std::fill(raw.begin(), raw.end(), 0.0);
        for (const std::size_t gl : gid_blocks[b]) {
          const index_t r = static_cast<index_t>(block_off_[b] + gl);
          if (!owner_[static_cast<std::size_t>(r)]) continue;
          raw[gl] = t < terms_.size() ? impact_(r, t) : impact_.row(r).sum();
        }
        std::size_t ind = 0;
        out[b].deserialize(raw, ind);
      }
      out.save(prefix + "_" + (t < terms_.size() ? terms_[t] : std::string("total")));
    }
  }

  const Eigen::MatrixXd & impacts() const {return impact_;}

 private:
  /// Location ids and owners of the rows: from the obs space where it has them, else (every
  /// task holding all observations) the serial index, owned by task 0.
  void setLayout(const ObsSpaces_ & obspaces, const std::vector<std::size_t> & sizes) {
    const bool withIds = efso::HasLocationIds<ObsSpace_>::value;
    if constexpr (efso::HasLocationIds<ObsSpace_>::value) {
      for (std::size_t b = 0; b < sizes.size(); ++b) {
        efso::locationLayout(obspaces[b].obsspace(), b, sizes[b], obspaces[b].obsname(),
                             keys_.begin() + block_off_[b], owner_.begin() + block_off_[b]);
      }
    }
    if (!withIds) {
      // every task must hold every observation
      std::size_t nrow = block_off_.back(), nmin = nrow, nmax = nrow;
      comm_.allReduceInPlace(nmin, eckit::mpi::min());
      comm_.allReduceInPlace(nmax, eckit::mpi::max());
      if (nmin != nmax) {
        throw eckit::NotImplemented("EFSO: these obs spaces have no location ids, so every "
                                    "task must hold all observations", Here());
      }
      for (std::size_t b = 0; b < sizes.size(); ++b) {
        for (std::size_t j = 0; j < sizes[b]; ++j) {
          const std::size_t r = block_off_[b] + j;
          keys_[r] = efso::ObsKey{b, j, 0};
          owner_[r] = comm_.rank() == 0;
        }
      }
    }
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
  const eckit::mpi::Comm & comm_;
  Eigen::MatrixXd impact_;                  ///< (local serial size, nterm)
  std::vector<std::size_t> block_off_;      ///< row of the first value of each obs space
  std::vector<efso::ObsKey> keys_;          ///< identity of each row
  std::vector<bool> owner_;                 ///< this task owns the row's observation
};

}  // namespace oops

#endif  // OOPS_ASSIMILATION_EFSOCALCULATOR_H_
