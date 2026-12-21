/*
 * (C) Copyright 2026 UCAR.
 *
 * This software is licensed under the terms of the Apache Licence Version 2.0
 * which can be obtained at http://www.apache.org/licenses/LICENSE-2.0.
 */

#ifndef OOPS_ASSIMILATION_EFSOREDUCTION_H_
#define OOPS_ASSIMILATION_EFSOREDUCTION_H_

#include <Eigen/Dense>

#include <cstddef>
#include <cstdint>
#include <string>
#include <type_traits>
#include <unordered_map>
#include <utility>
#include <vector>

#include "eckit/exception/Exceptions.h"
#include "eckit/mpi/Comm.h"

namespace oops {
namespace efso {

/// Identity of one observation value, independent of the MPI layout: obs space, location id
/// (e.g. ioda ObsSpace::index()) and variable (channel) index.
struct ObsKey {
  std::uint64_t space;
  std::uint64_t id;
  std::uint64_t var;
  bool operator==(const ObsKey & o) const {return space == o.space && id == o.id && var == o.var;}
};

struct ObsKeyHash {
  static std::uint64_t mix(std::uint64_t x) {      // splitmix64 finalizer
    x += 0x9e3779b97f4a7c15ULL;
    x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
    x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
    return x ^ (x >> 31);
  }
  std::size_t operator()(const ObsKey & k) const {
    return static_cast<std::size_t>(mix(mix(mix(k.space) ^ k.id) ^ k.var));
  }
};

/// Obs spaces with location ids independent of the MPI layout and an owner ("patch") flag per
/// location (ioda: ObsSpace::index(), distribution()->patchObs()).
template <typename OS, typename = void>
struct HasLocationIds : std::false_type {};
template <typename OS>
struct HasLocationIds<OS, std::void_t<
    decltype(std::declval<const OS &>().index()),
    decltype(std::declval<const OS &>().distribution()->patchObs(
        std::declval<std::vector<bool> &>()))>> : std::true_type {};

/// \brief Keys and owner flags of the \p size serial values of obs space \p os (number
/// \p space): location-major layout, nvars = size / nlocs values per location.
template <typename OS, typename KeyIt, typename OwnerIt>
void locationLayout(const OS & os, std::size_t space, std::size_t size, const std::string & name,
                    KeyIt keys, OwnerIt owner) {
  const std::vector<std::size_t> & ids = os.index();
  const std::size_t nlocs = ids.size();
  if (nlocs == 0) {
    if (size != 0) {
      throw eckit::BadValue("EFSO: obs space " + name + " has values but no locations", Here());
    }
    return;
  }
  if (size % nlocs != 0) {
    throw eckit::BadValue("EFSO: obs space " + name + " has " + std::to_string(size) +
                          " values for " + std::to_string(nlocs) + " locations", Here());
  }
  std::vector<bool> patch(nlocs);
  os.distribution()->patchObs(patch);
  const std::size_t nvars = size / nlocs;
  for (std::size_t j = 0; j < size; ++j, ++keys, ++owner) {
    *keys = ObsKey{space, ids[j / nvars], j % nvars};
    *owner = patch[j / nvars];
  }
}

/// \brief Sums, over all tasks, the rows of \p values that belong to the same observation and
/// leaves each sum on the task that owns the observation.
///
/// \p values (nrow x nterm) holds this task's partial sums, one row per observation value it
/// holds, identified by \p keys; \p owner flags the rows of which this task is the owner. Every
/// observation must have exactly one owner among the tasks that hold it (ioda's patch
/// observations). On return the owners' rows hold the totals and the other rows are zero.
///
/// The partial sums meet on a rendezvous task chosen by a hash of the location, which sends
/// the totals back to the owners: two all-to-all exchanges, whose volume is the number of
/// rows owned or with a contribution, independent of the number of tasks and of the halo
/// width. Only rows that are owned or non-zero are sent.
inline void sumToOwners(const eckit::mpi::Comm & comm, const std::vector<ObsKey> & keys,
                        const std::vector<bool> & owner, Eigen::MatrixXd & values) {
  const std::size_t nrow = static_cast<std::size_t>(values.rows());
  const std::size_t nterm = static_cast<std::size_t>(values.cols());
  ASSERT(keys.size() == nrow && owner.size() == nrow);
  const std::size_t ntask = comm.size();
  const std::size_t rec1 = 5 + nterm;   // space, id, var, owner row (or -1), values
  auto destination = [&](const ObsKey & k) {
    // all variables of a location go to the same task
    return static_cast<std::size_t>(ObsKeyHash::mix(ObsKeyHash::mix(k.space) ^ k.id) % ntask);
  };

  // ---- 1. partial sums to the rendezvous tasks ----
  std::vector<std::vector<double>> send(ntask), recv(ntask);
  for (std::size_t r = 0; r < nrow; ++r) {
    const bool nonzero = !values.row(static_cast<Eigen::Index>(r)).isZero(0.0);
    if (!owner[r] && !nonzero) continue;
    std::vector<double> & buf = send[destination(keys[r])];
    buf.push_back(static_cast<double>(keys[r].space));
    buf.push_back(static_cast<double>(keys[r].id));
    buf.push_back(static_cast<double>(keys[r].var));
    buf.push_back(owner[r] ? static_cast<double>(r) : -1.0);
    buf.push_back(nonzero ? 1.0 : 0.0);
    for (std::size_t t = 0; t < nterm; ++t) buf.push_back(values(static_cast<Eigen::Index>(r),
                                                                 static_cast<Eigen::Index>(t)));
  }
  comm.allToAll(send, recv);

  // ---- 2. sums per observation on the rendezvous task ----
  struct Sum {
    std::vector<double> total;
    long ownerTask = -1;      // NOLINT(runtime/int)
    double ownerRow = -1.0;
  };
  std::unordered_map<ObsKey, Sum, ObsKeyHash> sums;
  std::string error;   // reported on every task, so that none waits in the next exchange
  for (std::size_t from = 0; from < ntask; ++from) {
    const std::vector<double> & buf = recv[from];
    ASSERT(buf.size() % rec1 == 0);
    for (std::size_t p = 0; p < buf.size(); p += rec1) {
      const ObsKey k{static_cast<std::uint64_t>(buf[p]), static_cast<std::uint64_t>(buf[p + 1]),
                     static_cast<std::uint64_t>(buf[p + 2])};
      Sum & s = sums[k];
      if (s.total.empty()) s.total.assign(nterm, 0.0);
      if (buf[p + 3] >= 0.0) {
        if (s.ownerTask >= 0 && error.empty()) {
          error = "EFSO: an observation has more than one owner task (obs space " +
                  std::to_string(k.space) + ", location id " + std::to_string(k.id) + ")";
        }
        s.ownerTask = static_cast<long>(from);   // NOLINT(runtime/int)
        s.ownerRow = buf[p + 3];
      }
      if (buf[p + 4] != 0.0) {
        for (std::size_t t = 0; t < nterm; ++t) s.total[t] += buf[p + 5 + t];
      }
    }
  }

  for (const auto & kv : sums) {
    if (kv.second.ownerTask < 0 && error.empty()) {
      error = "EFSO: an observation with contributions has no owner task (obs space " +
              std::to_string(kv.first.space) + ", location id " +
              std::to_string(kv.first.id) + ")";
    }
  }
  int failed = error.empty() ? 0 : 1;
  comm.allReduceInPlace(failed, eckit::mpi::max());
  if (failed) {
    throw eckit::BadValue(error.empty() ? std::string("EFSO: inconsistent observation "
                          "ownership on another task") : error, Here());
  }

  // ---- 3. totals back to the owners ----
  const std::size_t rec2 = 1 + nterm;   // owner row, totals
  std::vector<std::vector<double>> back(ntask), result(ntask);
  for (const auto & kv : sums) {
    const Sum & s = kv.second;
    std::vector<double> & buf = back[static_cast<std::size_t>(s.ownerTask)];
    buf.push_back(s.ownerRow);
    buf.insert(buf.end(), s.total.begin(), s.total.end());
  }
  comm.allToAll(back, result);

  values.setZero();
  std::size_t nset = 0;
  for (std::size_t from = 0; from < ntask; ++from) {
    const std::vector<double> & buf = result[from];
    ASSERT(buf.size() % rec2 == 0);
    for (std::size_t p = 0; p < buf.size(); p += rec2) {
      const Eigen::Index r = static_cast<Eigen::Index>(buf[p]);
      ASSERT(r >= 0 && static_cast<std::size_t>(r) < nrow && owner[static_cast<std::size_t>(r)]);
      for (std::size_t t = 0; t < nterm; ++t) values(r, static_cast<Eigen::Index>(t)) =
                                                buf[p + 1 + t];
      ++nset;
    }
  }
  std::size_t nowned = 0;
  for (std::size_t r = 0; r < nrow; ++r) {
    if (owner[r]) ++nowned;
  }
  ASSERT(nset == nowned);
}

}  // namespace efso
}  // namespace oops

#endif  // OOPS_ASSIMILATION_EFSOREDUCTION_H_
