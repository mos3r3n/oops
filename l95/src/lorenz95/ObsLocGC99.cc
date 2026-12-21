/*
 * (C) Copyright 2020-2021 UCAR
 *
 * This software is licensed under the terms of the Apache Licence Version 2.0
 * which can be obtained at http://www.apache.org/licenses/LICENSE-2.0.
 */

#include "lorenz95/ObsLocGC99.h"

#include <algorithm>
#include <cmath>
#include <vector>

#include "eckit/config/Configuration.h"
#include "eckit/geometry/Point3.h"

#include "lorenz95/Iterator.h"
#include "lorenz95/ObsTable.h"
#include "lorenz95/ObsVec1D.h"

#include "oops/generic/gc99.h"

// -----------------------------------------------------------------------------
namespace lorenz95 {

// -----------------------------------------------------------------------------

ObsLocGC99::ObsLocGC99(const eckit::Configuration & config, const ObsTable & obsdb)
  : rscale_(config.getDouble("lengthscale")), obsdb_(obsdb)
{}

// -----------------------------------------------------------------------------

void ObsLocGC99::computeLocalization(const Iterator & iterator, ObsVec1D & locfactor) const {
  std::vector<double> locations = obsdb_.locations();
  eckit::geometry::Point3 center = *iterator;
  for (unsigned int ii=0; ii < obsdb_.nobs(); ++ii) {
    double curdist = std::abs(center[0] - locations[ii]);
    curdist = std::min(curdist, 1.-curdist);
    if (curdist >= rscale_) {
      locfactor[ii] = locfactor.missing();
    } else {
      locfactor[ii] *= oops::gc99(curdist/rscale_);
    }
  }
}

// -----------------------------------------------------------------------------

double ObsLocGC99::computeLocalization(const eckit::geometry::Point3 & point1,
                                       const eckit::geometry::Point3 & point2) const {
  double curdist = std::abs(point1[0] - point2[0]);
  curdist = std::min(curdist, 1.-curdist);
  if (curdist >= rscale_) {
    return 0.0;
  } else {
    return oops::gc99(curdist/rscale_);
  }
}

// -----------------------------------------------------------------------------

bool ObsLocGC99::computeLocalizationSparse(const Iterator & iterator, std::vector<size_t> & index,
                                           std::vector<double> & value, bool select,
                                           size_t & size) const {
  return computeLocalizationSparseAt(*iterator, index, value, select, size);
}

// -----------------------------------------------------------------------------

bool ObsLocGC99::computeLocalizationSparseAt(const eckit::geometry::Point3 & center,
                                             std::vector<size_t> & index,
                                             std::vector<double> & value, bool select,
                                             size_t & size) const {
  const std::vector<double> locations = obsdb_.locations();
  size = obsdb_.nobs();
  double x = std::fmod(center[0], 1.0);   // periodic domain [0, 1)
  if (x < 0.0) x += 1.0;
  const eckit::geometry::Point3 centre(x, center[1], center[2]);
  if (select) {
    index.clear();
    value.clear();
    for (size_t ii = 0; ii < size; ++ii) {
      double curdist = std::abs(centre[0] - locations[ii]);
      curdist = std::min(curdist, 1. - curdist);
      if (curdist < rscale_) {
        index.push_back(ii);
        value.push_back(oops::gc99(curdist / rscale_));
      }
    }
  } else {   // filter the previous localizations' list, as the dense form multiplies
    size_t kept = 0;
    for (size_t jj = 0; jj < index.size(); ++jj) {
      double curdist = std::abs(centre[0] - locations[index[jj]]);
      curdist = std::min(curdist, 1. - curdist);
      if (curdist >= rscale_) continue;
      index[kept] = index[jj];
      value[kept] = value[jj] * oops::gc99(curdist / rscale_);
      ++kept;
    }
    index.resize(kept);
    value.resize(kept);
  }
  return true;
}

// -----------------------------------------------------------------------------

void ObsLocGC99::print(std::ostream & os) const {
  os << "Gaspari-Cohn localization with lengthscale=" << rscale_;
}

// -----------------------------------------------------------------------------

}  // namespace lorenz95
