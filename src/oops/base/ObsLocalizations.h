/*
 * (C) Copyright 2021 UCAR.
 *
 * This software is licensed under the terms of the Apache Licence Version 2.0
 * which can be obtained at http://www.apache.org/licenses/LICENSE-2.0.
 */

#ifndef OOPS_BASE_OBSLOCALIZATIONS_H_
#define OOPS_BASE_OBSLOCALIZATIONS_H_

#include <memory>
#include <string>
#include <utility>
#include <vector>

#include <boost/noncopyable.hpp>

#include "oops/base/Departures.h"
#include "oops/base/ObsSpaces.h"
#include "oops/interface/ObsLocalization.h"
#include "oops/util/Printable.h"

namespace oops {

// -----------------------------------------------------------------------------
/// \brief Container for ObsLocalizations for all observation types that are used in DA
///        obsLocalizations will also loop through localizations specified for each obs space
///        and update localization factors in this loop.
template <typename MODEL, typename OBS>
class ObsLocalizations : public util::Printable,
                         private boost::noncopyable {
  typedef GeometryIterator<MODEL>  GeometryIterator_;
  typedef Departures<OBS>          Observations_;
  typedef ObsLocalization<MODEL, OBS> ObsLocalization_;
  typedef ObsSpaces<OBS>           ObsSpaces_;

 public:
  static const std::string classname() {return "oops::ObsLocalizations";}

  ObsLocalizations(const eckit::Configuration &, const ObsSpaces_ &);

  void computeLocalization(const GeometryIterator_ & point,
                           Observations_ & obsvectors) const;
  double computeLocalization(const eckit::geometry::Point3 & point1,
                             const eckit::geometry::Point3 & point2) const;
  /// Vertical coordinate of ObsVector element \p jelement of obs space \p jj (the first
  /// localization of the obs space that has one); false if none has
  bool verticalCoordinate(const size_t jj, const size_t jelement, double & vcoord) const {
    for (size_t oli = 0; oli < local_[jj].size(); ++oli) {
      if (local_[jj][oli] && local_[jj][oli]->verticalCoordinate(jelement, vcoord)) return true;
    }
    return false;
  }

  /// Localization between two points with the localizations of obs space \p jj only
  double computeLocalization(const eckit::geometry::Point3 & point1,
                             const eckit::geometry::Point3 & point2, const size_t jj) const {
    double localization = 1.0;
    for (size_t oli = 0; oli < local_[jj].size(); ++oli) {
      if (local_[jj][oli]) localization *= local_[jj][oli]->computeLocalization(point1, point2);
    }
    return localization;
  }

  /// Dense localization of obs space \p jj only (as computeLocalization does for all)
  template <typename OBSVECTOR>
  void computeLocalization(const GeometryIterator_ & point, size_t jj,
                           OBSVECTOR & locfactor) const {
    locfactor.ones();
    for (size_t oli = 0; oli < local_[jj].size(); ++oli) {
      if (local_[jj][oli]) local_[jj][oli]->computeLocalization(point, locfactor);
    }
  }

  /// Sparse localization of obs space \p jj: the local observations as ObsVector element
  /// indices (increasing) and their factors, chained over the obs space's localizations.
  /// Returns false if any of them has no sparse form, or there is none (all observations would
  /// be local): the caller then uses the dense form. \p size: length of the dense vector.
  bool computeLocalizationSparse(const GeometryIterator_ & point, size_t jj,
                                 std::vector<size_t> & index, std::vector<double> & value,
                                 size_t & size) const {
    return sparse(jj, index, value, size, [&](const ObsLocalization_ & ol, bool first,
                                               size_t & sz) {
      return ol.computeLocalizationSparse(point, index, value, first, sz);});
  }
  /// The same at a model-space location (lon, lat, vertical coordinate) instead of a grid
  /// point (EFSO moving localization). False if a localization has no such form.
  bool computeLocalizationSparse(const eckit::geometry::Point3 & point, size_t jj,
                                 std::vector<size_t> & index, std::vector<double> & value,
                                 size_t & size) const {
    return sparse(jj, index, value, size, [&](const ObsLocalization_ & ol, bool first,
                                               size_t & sz) {
      return ol.computeLocalizationSparseAt(point, index, value, first, sz);});
  }

 private:
  template <typename F>
  bool sparse(size_t jj, std::vector<size_t> & index, std::vector<double> & value,
              size_t & size, const F & compute) const {
    index.clear();
    value.clear();
    if (local_[jj].empty()) return false;
    for (size_t oli = 0; oli < local_[jj].size(); ++oli) {
      if (!local_[jj][oli]) return false;
      size_t sz = 0;
      if (!compute(*local_[jj][oli], oli == 0, sz)) return false;
      if (oli == 0) {
        size = sz;
      } else if (sz != size) {
        return false;
      }
    }
    return true;
  }

  void print(std::ostream &) const;
  std::vector< std::vector<std::unique_ptr<ObsLocalization_> >> local_;
};

// -----------------------------------------------------------------------------

template <typename MODEL, typename OBS>
ObsLocalizations<MODEL, OBS>::ObsLocalizations(const eckit::Configuration & config,
                                               const ObsSpaces_ & obspaces) {
  Log::trace() << "ObsLocalizations<MODEL, OBS>::create starting" << std::endl;
  std::vector<eckit::LocalConfiguration> obsconf = config.getSubConfigurations();
  //  loop over ob spaces
  for (size_t jj = 0; jj < obsconf.size(); ++jj) {
    //  retrieve a vector of obs localizations and loop over them
    std::vector<eckit::LocalConfiguration> obsLocConfigs =
                        obsconf[jj].getSubConfigurations("obs localizations");
    std::vector<std::unique_ptr<ObsLocalization_> > tmpVector;
    for (size_t oli = 0; oli < obsLocConfigs.size(); ++oli) {
      tmpVector.emplace_back(new ObsLocalization_(obsLocConfigs[oli], obspaces[jj]));
    }
    //  move a vector of unique pointers form temp array to vector of vectors
    local_.emplace_back(std::move(tmpVector));
  }
  Log::trace() << "ObsLocalizations<MODEL, OBS>::create done" << std::endl;
}

// -----------------------------------------------------------------------------

template <typename MODEL, typename OBS>
void ObsLocalizations<MODEL, OBS>::computeLocalization(const GeometryIterator_ & point,
                                                       Observations_ & locfactor) const {
  //  initialize locfactors to ones and then update them in the loop below
  locfactor.ones();
  for (size_t jj = 0; jj < local_.size(); ++jj) {
    for (size_t oli = 0; oli < local_[jj].size(); ++oli) {
      if (local_[jj][oli]) local_[jj][oli]->computeLocalization(point, locfactor[jj]);
    }
  }
}

// -----------------------------------------------------------------------------

template <typename MODEL, typename OBS>
double ObsLocalizations<MODEL, OBS>::computeLocalization(
      const eckit::geometry::Point3 & point1,
      const eckit::geometry::Point3 & point2) const {
  //  initialize localization to 1.0 and then update it in the loop below
  double localization = 1.0;
  for (size_t jj = 0; jj < local_.size(); ++jj) {
    for (size_t oli = 0; oli < local_[jj].size(); ++oli) {
      if (local_[jj][oli]) localization *= local_[jj][oli]->computeLocalization(point1, point2);
    }
  }
  return localization;
}

// -----------------------------------------------------------------------------

template<typename MODEL, typename OBS>
void ObsLocalizations<MODEL, OBS>::print(std::ostream & os) const {
  for (size_t jj = 0; jj < local_.size(); ++jj) {
    for (size_t oli = 0; oli < local_[jj].size(); ++oli) {
      if (local_[jj][oli]) {
        os << "Obs space [" << jj << "] " << *local_[jj][oli];
      }
    }
  }
}

// -----------------------------------------------------------------------------

}  // namespace oops

#endif  // OOPS_BASE_OBSLOCALIZATIONS_H_
