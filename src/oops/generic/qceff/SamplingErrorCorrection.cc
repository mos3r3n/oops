/*
 * (C) Copyright 2026-2026 UCAR.
 *
 * This software is licensed under the terms of the Apache Licence Version 2.0
 * which can be obtained at http://www.apache.org/licenses/LICENSE-2.0.
 */

#include "oops/generic/qceff/SamplingErrorCorrection.h"

#include <netcdf.h>

#include <cmath>
#include <cstdint>
#include <string>
#include <vector>

#include "eckit/exception/Exceptions.h"

namespace oops {
namespace qceff {

namespace {
void ncCheck(const int status, const std::string & filename, const std::string & what) {
  if (status != NC_NOERR) {
    throw eckit::UserError("sampling error correction table " + filename + ": " + what + ": " +
                           nc_strerror(status), Here());
  }
}
}  // namespace

// -----------------------------------------------------------------------------

SamplingErrorCorrection::SamplingErrorCorrection(const std::string & filename,
                                                 const size_t nens) {
  int ncid, dimid, varid;
  ncCheck(nc_open(filename.c_str(), NC_NOWRITE, &ncid), filename, "open");
  size_t nsizes = 0, nb = 0;
  ncCheck(nc_inq_dimid(ncid, "ens_sizes", &dimid), filename, "dimension ens_sizes");
  ncCheck(nc_inq_dimlen(ncid, dimid, &nsizes), filename, "dimension ens_sizes");
  ncCheck(nc_inq_dimid(ncid, "bins", &dimid), filename, "dimension bins");
  ncCheck(nc_inq_dimlen(ncid, dimid, &nb), filename, "dimension bins");
  if (nb != nbins) {
    nc_close(ncid);
    throw eckit::UserError("sampling error correction table " + filename + ": " +
                           std::to_string(nb) + " bins, expected " + std::to_string(nbins),
                           Here());
  }
  std::vector<int> sizes(nsizes);
  ncCheck(nc_inq_varid(ncid, "ens_sizes", &varid), filename, "variable ens_sizes");
  if (nsizes > 0) ncCheck(nc_get_var_int(ncid, varid, sizes.data()), filename, "ens_sizes");
  size_t index = nsizes;
  for (size_t k = 0; k < nsizes; ++k) {
    if (sizes[k] == static_cast<int>(nens)) index = k;
  }
  if (index == nsizes) {
    nc_close(ncid);
    throw eckit::UserError("sampling error correction table " + filename + " has no entry "
                           "for ensemble size " + std::to_string(nens) + " (DART's "
                           "gen_sampling_err_table adds one)", Here());
  }
  trueCorrelMean_.resize(nbins);
  alpha_.resize(nbins);
  const size_t start[2] = {index, 0};
  const size_t count[2] = {1, nbins};
  ncCheck(nc_inq_varid(ncid, "true_corr_mean", &varid), filename, "variable true_corr_mean");
  ncCheck(nc_get_vara_double(ncid, varid, start, count, trueCorrelMean_.data()), filename,
          "true_corr_mean");
  ncCheck(nc_inq_varid(ncid, "alpha", &varid), filename, "variable alpha");
  ncCheck(nc_get_vara_double(ncid, varid, start, count, alpha_.data()), filename, "alpha");
  ncCheck(nc_close(ncid), filename, "close");
}

// -----------------------------------------------------------------------------

SamplingErrorCorrection::SamplingErrorCorrection(const std::vector<double> & trueCorrelMean,
                                                 const std::vector<double> & alpha)
  : trueCorrelMean_(trueCorrelMean), alpha_(alpha) {
  if (trueCorrelMean_.size() != nbins || alpha_.size() != nbins) {
    throw eckit::BadParameter("SamplingErrorCorrection: the table has 200 entries", Here());
  }
}

// -----------------------------------------------------------------------------

void SamplingErrorCorrection::lookup(const double scorrel, double & expectedCorrel,
                                     double & alpha) const {
  // linear interpolation between the bin centres -0.995, -0.985, ..., 0.995; towards the
  // ends of [-1, 1] to (expected correlation, alpha) = (+-1, 1)
  double correl;
  if (scorrel < -1.0) {
    correl = -1.0;
    alpha = 1.0;
  } else if (scorrel > 1.0) {
    correl = 1.0;
    alpha = 1.0;
  } else if (scorrel <= -0.995) {
    const double fract = (scorrel + 1.0) / 0.005;
    correl = (trueCorrelMean_[0] + 1.0) * fract - 1.0;
    alpha = (alpha_[0] - 1.0) * fract + 1.0;
  } else if (scorrel >= 0.995) {
    const double fract = (scorrel - 0.995) / 0.005;
    correl = (1.0 - trueCorrelMean_[nbins - 1]) * fract + trueCorrelMean_[nbins - 1];
    alpha = (1.0 - alpha_[nbins - 1]) * fract + alpha_[nbins - 1];
  } else {
    // DART's 1-based low_indx in [1, 199]; here 0-based in [0, 198]
    int64_t low = static_cast<int64_t>(std::floor((scorrel + 0.995) / 0.01 + 1.0)) - 1;
    if (low < 0) low = 0;
    if (low > static_cast<int64_t>(nbins) - 2) low = nbins - 2;
    const double lowCorrel = -0.995 + low * 0.01;
    const double highCorrel = lowCorrel + 0.01;
    const double fract = (scorrel - lowCorrel) / (highCorrel - lowCorrel);
    correl = (trueCorrelMean_[low + 1] - trueCorrelMean_[low]) * fract + trueCorrelMean_[low];
    alpha = (alpha_[low + 1] - alpha_[low]) * fract + alpha_[low];
  }
  // the Monte Carlo table must not give a ratio outside [0, 1]: other sign -> 0, same sign
  // -> not larger in absolute value
  expectedCorrel = correl;
  if (expectedCorrel * scorrel <= 0.0) {
    expectedCorrel = 0.0;
  } else if (std::abs(expectedCorrel) > std::abs(scorrel)) {
    expectedCorrel = scorrel;
  }
}

// -----------------------------------------------------------------------------

double SamplingErrorCorrection::correct(const double regCoef, const double scorrel) const {
  double expected, alpha;
  lookup(scorrel, expected, alpha);
  // (a very small correlation: the regression is safely 0, and no division by ~0)
  if (std::abs(scorrel) > 0.001) return regCoef * (expected / scorrel) * alpha;
  return 0.0;
}

// -----------------------------------------------------------------------------

}  // namespace qceff
}  // namespace oops
