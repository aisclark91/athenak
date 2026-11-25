//========================================================================================
// Athena++ astrophysical MHD code, Kokkos version
// Copyright(C) 2020 James M. Stone <jmstone@ias.edu> and the Athena code team
// Licensed under the 3-clause BSD License (the "LICENSE")
//========================================================================================
//! \file blast.cpp
//! \brief Problem generator for spherical blast wave problem.
//!
//! REFERENCE: P. Londrillo & L. Del Zanna, "High-order upwind schemes for
//!   multidimensional MHD", ApJ, 530, 508 (2000), and references therein.

#include <cmath>

#include <algorithm>
#include <sstream>
#include <string>
#include <iostream>
#include <limits>
#include <vector>
#include <cstdlib>

#include "parameter_input.hpp"
#include "athena.hpp"
#include "mesh/mesh.hpp"
#include "eos/eos.hpp"
#include "mhd/mhd.hpp"
#include "dyn_grmhd/dyn_grmhd.hpp"
#include "coordinates/adm.hpp"
#include "coordinates/cell_locations.hpp"
#include "units/units.hpp"
#include "pgen/num_ejecta/numerical_ejecta.hpp"


namespace {

  // Injection:
  Real t_ce_start;
  Real t_eng;
  Real t_wind;
  Real t_start_num_ej;  
  Real t_num;
  bool set_eng;
  bool set_wind;
  Real mask_tol_ej;
  Real epsilon_tol_ej;
  Real r0_ejecta;
  bool ibm_vol_frac;   // scale the cut-cell forcing by the inside volume fraction

  // Expansion:
  Real h0;
  bool is_expanding;
  Real epsilon_h0;
  Real t_exp_max;

  // FLRW metric stage time. pm->time stays at t^n through all RK stages, but the metric
  // set by the SetADM task (after the RK update and the user sources, before C2P) belongs
  // to the state just produced, at t^n + c_s*dt. SetUserSources gets bdt = beta_s*dt in
  // every stage, before SetADM, and maps beta_s -> c_s. For rk1/rk2/rk3 every stage ends
  // at t^n + dt except rk3 stage 2 (beta = 1/4), which ends at t^n + dt/2.
  bool stage_time_ok = false;   // integrator is rk1/rk2/rk3
  int  stage_ncycle = -1;       // cycle in which stage_time was set
  Real stage_time = 0.0;

  // Central Engine Variables:
  Real Lj_eng;
  Real vr_eng;
  Real Gamma_inf_eng;
  Real theta_j_eng;
  Real sigma_eng;

  // Pulsar Wind:
  Real B_star_wind;  
  Real R_star_wind; 
  Real P_star_wind;  
  Real w_eq_wind;  
  Real sigma_w_wind; 
  Real u_w_wind;

  //Numerical Ejecta:
  std::vector<Block> numerical_data;
  int kNTheta_ej;
  int kNTime_ej;
  Real nu_mdot_ej;
  Real nu_vel_ej;
  Real nu_temp_ej;
  Real delta_mdot_ej;
  Real d_ism_ej;

  // Initial atmosphere (code units: g/km^3 and km):
  Real r_factor_atm; // atmosphere r_in = r_factor_atm*r0_ejecta (>= 1, off the deposition shell)
  Real atm_rho_in;   // constant density for r <= r_in
  Real atm_rho_out;  // density at r_in + atm_band
  Real atm_band;     // width of the power-law transition outside r_in

  //Functors:
  void SetADMVariablesToFLRW(MeshBlockPack *pmbp);
  void SetNumericalEjecta(Mesh* pm, const Real bdt, const bool mask_cone);
  void SetCentralEngine(Mesh* pm, const Real bdt);
  void SetPulsarWind(Mesh* pm, const Real bdt);
  void SetUserSources(Mesh* pm, const Real bdt);
}


KOKKOS_INLINE_FUNCTION
Real den_eq(const Real &B_star, const Real &R_star, const Real &P_star, const Real &r0, 
            const Real &w_eq, const Real &sigma_w) {
  Real c_cgs = units::Units::speed_of_light_cgs;
  Real km_to_cm = 1.0e5;
  Real Lw = 2/(3*c_cgs)*SQR(B_star)*Kokkos::pow(R_star, 4)*SQR(2.0*M_PI/P_star); 
  Real Bw2 = 3.0*Lw/(2.0*SQR(r0*km_to_cm)*c_cgs);
  Real den_w = Bw2/(SQR(w_eq*c_cgs)*sigma_w);
  return den_w;
}


KOKKOS_INLINE_FUNCTION
Real Interpolate1D(Real &var_i, Real &var_i1, Real &x_i, Real &x_i1, Real &x) {
  Real m = (var_i1 - var_i)/(x_i1 - x_i);
  return m*(x - x_i) + var_i;
}


KOKKOS_INLINE_FUNCTION
int FindTimeIndex(int ith, const DualArray2D<Real> &time, Real t) {
  int size = time.view_device().extent(1);
  int index = 0;

  if(t <= time.d_view(ith,0)) {
    index = 0;
  }

  for(int j=1; j<size; j++) {
    if(t>time.d_view(ith,j-1) && t<=time.d_view(ith, j)) {
      index = j-1;
      break;
    }
  }

  if(t > time.d_view(ith, size-1)){
    index = size-2;
  }

  return index;
}


KOKKOS_INLINE_FUNCTION
int FindThetaIndex(const DualArray1D<Real> &theta, Real th) {

  int size = theta.view_device().extent(0);
  int index = 0;

  if (th <= theta.d_view(0)) {
    index = 0;
  }

  for(int i=1; i<size; i++) {
    if (th > theta.d_view(i-1) && th <= theta.d_view(i)) {
      index = i-1;
      break;
    }
  }

  if (th > theta.d_view(size-1)) {
    index = size-2;
  }

  return index;
}


KOKKOS_INLINE_FUNCTION
Real Interpolate2D(const DualArray1D<Real> &theta, const DualArray2D<Real> &time, 
  const DualArray2D<Real>& var_ej, Real index, Real th, Real t) {

  Real var;
  int size = time.view_device().extent(1);
  // Clamp to the tabulated theta range to avoid linear extrapolation near the poles
  int nth = theta.view_device().extent(0);
  th = fmin(fmax(th, theta.d_view(0)), theta.d_view(nth-1));
  int ith = FindThetaIndex(theta, th);
  int jt  = FindTimeIndex(ith, time, t);
  int kt  = FindTimeIndex(ith+1, time, t);
  
  Real jtmax = time.d_view(ith, size-1);
  Real ktmax = time.d_view(ith+1, size-1);

  Real th_i = theta.d_view(ith);
  Real tm_j = time.d_view(ith, jt);
  Real tm_j1 = time.d_view(ith, jt+1);
  Real var_i;

  if(t <= tm_j) {
    Real var_ij = var_ej.d_view(ith, jt);
    var_i = var_ij;
  } else if(t > tm_j && t < jtmax) {
    Real var_ij = var_ej.d_view(ith, jt);
    Real var_ij1 = var_ej.d_view(ith,jt+1);
    var_i = Interpolate1D(var_ij, var_ij1, tm_j, tm_j1, t);
  } else {
    Real var_ij1 = var_ej.d_view(ith,jt+1);
    //var_i = var_ij1 * Kokkos::exp(-(t-jtmax)/t_relax);
    var_i = var_ij1 * Kokkos::pow(t/jtmax, index);
  }

  Real th_i1 = theta.d_view(ith+1);
  Real tm_k = time.d_view(ith+1, kt);
  Real tm_k1 = time.d_view(ith+1, kt+1);
  Real var_i1;

  if(t <= tm_k) {
    Real var_ik = var_ej.d_view(ith+1, kt);
    var_i1 = var_ik;
  } else if(t > tm_k && t < ktmax) {
    Real var_ik = var_ej.d_view(ith+1, kt);
    Real var_ik1 = var_ej.d_view(ith+1,kt+1);
    var_i1 = Interpolate1D(var_ik, var_ik1, tm_k, tm_k1, t);
  } else {
    Real var_ik1 = var_ej.d_view(ith+1,kt+1);
    //var_i1 = var_ik1 *  Kokkos::exp(-(t-ktmax)/t_relax);
    var_i1 = var_ik1 * Kokkos::pow(t/ktmax, index);
  }

  var = Interpolate1D(var_i, var_i1, th_i, th_i1, th);
  return var;
}

KOKKOS_INLINE_FUNCTION
Real TransitionEpsilon(const Real &epsilon_tol, const Real &r0, const Real &rad) {
  // Smooth step: 1 for rad < r0 - epsilon_tol, 0 for rad > r0 + epsilon_tol.
  // Only used by SetPulsarWind; the ejecta and the engine use the immersed boundary.
  Real dist = rad - r0;
  Real s = fmin(fmax(dist/epsilon_tol, -1.0), 1.0);
  return 0.5*(1.0 - s - M_1_PI*sin(M_PI*s));
}


KOKKOS_INLINE_FUNCTION
Real TargetFunction(const Real xx, const Real yy, const Real zz, const Real r0) {
  // Level set of the immersed body: < 0 inside the r0-sphere, > 0 outside.
  return SQR(xx) + SQR(yy) + SQR(zz) - SQR(r0);
}


KOKKOS_INLINE_FUNCTION
bool EjectaPrim(const DualArray1D<Real> &theta_tm, const DualArray2D<Real> &time_tm,
                const DualArray2D<Real> &mdot_tm, const DualArray2D<Real> &vel_tm,
                const DualArray2D<Real> &temp_tm, const Real nu_mdot, const Real nu_vel,
                const Real nu_temp, const Real delta_mdot, const Real d_ism,
                const Real nx, const Real ny, const Real nz, const Real r_eval,
                const Real t_cgs, Real prim[5]) {
  // Ejecta primitives (code units) along the unit vector (nx,ny,nz) at radius r_eval:
  //   prim = {rho, W v^x, W v^y, W v^z, p}
  // Returns false where the data has no outflow or falls below d_ism.
  const Real cm_to_km = 1.0e-5;
  const Real km_to_cm = 1.0/cm_to_km;
  const Real c_cgs = units::Units::speed_of_light_cgs;
  const Real a_cgs = units::Units::rad_constant_cgs;

  Real th = acos(fmin(1.0, fmax(-1.0, nz)));
  Real mdot = Interpolate2D(theta_tm, time_tm, mdot_tm, nu_mdot, th, t_cgs);
  Real n_cil = sqrt(SQR(nx) + SQR(ny));
  if (n_cil > 0.0 && delta_mdot > 0.0) {
    mdot *= (1.0 + delta_mdot*ny/n_cil);
  }
  Real veloc = Interpolate2D(theta_tm, time_tm, vel_tm, nu_vel, th, t_cgs);

  // Negated comparisons so that NaN is rejected as well.
  if (!(mdot > 0.0) || !(veloc > 0.0) || !(veloc < c_cgs)) return false;

  Real w = 1.0/sqrt(1.0 - SQR(veloc/c_cgs));
  Real den = mdot/(4*M_PI*SQR(r_eval*km_to_cm)*w*veloc);
  Real temp = Interpolate2D(theta_tm, time_tm, temp_tm, nu_temp, th, t_cgs);
  Real pres = a_cgs*pow(temp, 4)/3.0;

  // cgs -> [M] = g, [L] = km, [c] = 1
  const Real g_cm3_to_g_km3 = 1.0/(cm_to_km*cm_to_km*cm_to_km);
  const Real dyne_to_g_km3 = 1.0/SQR(c_cgs)*g_cm3_to_g_km3;
  den  *= g_cm3_to_g_km3;
  pres *= dyne_to_g_km3;
  veloc /= c_cgs;

  if (!(den >= d_ism) || !Kokkos::isfinite(den) || !Kokkos::isfinite(pres)) return false;

  prim[0] = den;
  prim[1] = w*veloc*nx;
  prim[2] = w*veloc*ny;
  prim[3] = w*veloc*nz;
  prim[4] = pres;
  return true;
}


KOKKOS_INLINE_FUNCTION
void PrimToConsFlat(const Real prim[5], const Real gamma, Real cons[5]) {
  // Flat-space (pre-FLRW) conserved variables from {rho, W v^i, p}.
  Real w = sqrt(1.0 + SQR(prim[1]) + SQR(prim[2]) + SQR(prim[3]));
  Real h = 1.0 + gamma/(gamma - 1.0)*prim[4]/prim[0];
  cons[0] = prim[0]*w;
  cons[1] = prim[0]*h*w*prim[1];
  cons[2] = prim[0]*h*w*prim[2];
  cons[3] = prim[0]*h*w*prim[3];
  cons[4] = prim[0]*h*w*w - prim[4] - prim[0]*w;
}


KOKKOS_INLINE_FUNCTION
Real PlaneCubeVolume(Real m1, Real m2, Real m3, const Real a) {
  // Scardovelli & Zaleski (2000), JCP 164, 228: volume of the unit cube below the plane
  // m1 y1 + m2 y2 + m3 y3 = a, with m_i >= 0, m1 + m2 + m3 = 1 and 0 <= a <= 1/2.
  // (For a > 1/2 use the symmetry V(a) = 1 - V(1 - a).)
  // Sort so that m1 <= m2 <= m3.
  Real tmp;
  if (m1 > m2) { tmp = m1; m1 = m2; m2 = tmp; }
  if (m2 > m3) { tmp = m2; m2 = m3; m3 = tmp; }
  if (m1 > m2) { tmp = m1; m1 = m2; m2 = tmp; }
  // Floor on the smallest slopes: the formulas below divide by m1 and m2. A plane
  // (nearly) aligned with a grid axis has m1 -> 0; the floor changes V by O(1e-8).
  const Real m_min = 1.0e-8;
  m1 = fmax(m1, m_min);
  m2 = fmax(m2, m_min);
  const Real m12 = m1 + m2;

  if (a <= 0.0) return 0.0;
  if (a < m1) {
    // plane cuts off a corner tetrahedron
    return a*a*a/(6.0*m1*m2*m3);
  } else if (a < m2) {
    return a*(a - m1)/(2.0*m2*m3) + m1*m1/(6.0*m2*m3);
  } else if (a < fmin(m12, m3)) {
    return (a*a*(3.0*m12 - a) + m1*m1*(m1 - 3.0*a) + m2*m2*(m2 - 3.0*a))
           /(6.0*m1*m2*m3);
  } else if (m3 < m12) {
    return (a*a*(3.0 - 2.0*a) + m1*m1*(m1 - 3.0*a) + m2*m2*(m2 - 3.0*a)
            + m3*m3*(m3 - 3.0*a))/(6.0*m1*m2*m3);
  } else {
    // plane crosses only the four edges parallel to the m3 axis
    return (2.0*a - m12)/(2.0*m3);
  }
}


KOKKOS_INLINE_FUNCTION
Real CutCellInsideFraction(const Real nx, const Real ny, const Real nz, const Real d,
                           const Real dx1, const Real dx2, const Real dx3) {
  // Fraction of a cell that lies inside the r0-sphere, with the sphere replaced by its
  // tangent plane at x_b = r0 rhat (error O(dx/r0)):
  //   inside  <=>  rhat.(x - x_c) <= d,   d = r0 - |x_c| (signed distance, > 0 inside).
  // In cell coordinates y in [0,1]^3 (axes flipped so that all slopes are >= 0) this is
  //   sum_i a_i y_i <= d + A/2,  a_i = |n_i| dx_i,  A = sum_i a_i,
  // i.e. the plane-cube problem with m_i = a_i/A and alpha = 1/2 + d/A.
  // Returns 1 for a cell fully inside and 0 for a cell fully outside.
  const Real a1 = fabs(nx)*dx1;
  const Real a2 = fabs(ny)*dx2;
  const Real a3 = fabs(nz)*dx3;
  const Real A = a1 + a2 + a3;
  const Real alpha = 0.5 + d/A;
  if (alpha >= 1.0) return 1.0;
  if (alpha <= 0.0) return 0.0;
  if (alpha > 0.5) return 1.0 - PlaneCubeVolume(a1/A, a2/A, a3/A, 1.0 - alpha);
  return PlaneCubeVolume(a1/A, a2/A, a3/A, alpha);
}


KOKKOS_INLINE_FUNCTION
Real AtmDensity(const Real rad, const Real r_in, const Real r_out, const Real rho_in,
                const Real rho_out, const Real n_out, const Real rho_floor) {
  // Broken power-law atmosphere, continuous at r_in and r_out:
  //   r <= r_in          : rho_in
  //   r_in < r <= r_out  : rho_in*(r/r_in)^(-n), n set so rho(r_out) = rho_out
  //   r > r_out          : max(rho_out*(r/r_out)^(-n_out), rho_floor)
  if (rad <= r_in) return rho_in;
  if (rad <= r_out) {
    Real n = log(rho_in/rho_out)/log(r_out/r_in);
    return rho_in*pow(rad/r_in, -n);
  }
  return fmax(rho_out*pow(rad/r_out, -n_out), rho_floor);
}

//----------------------------------------------------------------------------------------
//! \fn ProblemGenerator::UserProblem_()
//! \brief Problem Generator for spherical blast problem

void ProblemGenerator::UserProblem(ParameterInput *pin, const bool restart) {
  MeshBlockPack *pmbp = pmy_mesh_->pmb_pack;

  //Injection:
  mask_tol_ej    = pin->GetReal("problem", "mask_tol_ej");
  t_start_num_ej = pin->GetOrAddReal("problem", "t_start_num_ej", 0.0);
  epsilon_tol_ej = pin->GetReal("problem", "epsilon_tol_ej");
  t_ce_start     = pin->GetReal("problem", "t_ce_start");
  t_eng          = pin->GetReal("problem", "t_eng");
  t_num          = pin->GetReal("problem", "t_num");
  set_wind       = pin->GetOrAddBoolean("problem", "set_wind", false);
  set_eng        = pin->GetOrAddBoolean("problem", "set_eng", false);
  t_wind         = pin->GetReal("problem", "t_wind");
  r0_ejecta      = pin->GetReal("problem", "r0_ejecta");
  ibm_vol_frac   = pin->GetOrAddBoolean("problem", "ibm_vol_frac", true);

  if (set_eng && set_wind) {
    std::cout << "WARNING: Both engines are on. Please only turn on one choice" << std::endl;
  }

  //Expansion
  is_expanding = pin->GetOrAddBoolean("problem", "is_expanding", true);
  t_exp_max  = pin->GetReal("problem", "t_exp_max");
  Real vmax = pin->GetReal("problem", "vmax");
  Real rmax = pin->GetReal("problem", "rmax");
  epsilon_h0 = pin->GetReal("problem", "epsilon_h0");

  if (is_expanding) {  
    h0 = vmax/rmax;
    if (pmbp->padm != nullptr) {
      pmbp->padm->SetADMVariables = &SetADMVariablesToFLRW;
    }
  } else {
    h0 = 0.0;
  }

  // Central Engine Radius:
  Lj_eng          = pin->GetReal("problem", "Lj_eng");
  vr_eng          = pin->GetReal("problem", "vr_eng"); 
  Gamma_inf_eng   = pin->GetReal("problem", "Gamma_inf_eng");
  theta_j_eng     = pin->GetReal("problem", "theta_j_eng");

  // Pulsar Wind:
  B_star_wind  = pin->GetReal("problem", "B_star_wind");
  R_star_wind  = pin->GetReal("problem", "R_star_wind");
  P_star_wind  = pin->GetReal("problem", "P_star_wind");
  w_eq_wind    = pin->GetReal("problem", "w_eq_wind");
  sigma_w_wind = pin->GetReal("problem", "sigma_w_wind");
  u_w_wind     = pin->GetReal("problem", "u_w_wind");

  //Ejecta:
  delta_mdot_ej = pin->GetReal("problem", "delta_mdot_ej");
  nu_mdot_ej = pin->GetReal("problem", "nu_mdot_ej");
  nu_vel_ej  = pin->GetReal("problem", "nu_vel_ej");
  nu_temp_ej = pin->GetReal("problem", "nu_temp_ej");
  d_ism_ej   = pin->GetReal("problem", "d_ism");

  // Initial atmosphere (densities in g/km^3 like d_ism, band in km):
  r_factor_atm = pin->GetOrAddReal("problem", "r_factor_atm", 1.0);  // 1.0 = old behaviour
  atm_rho_in  = pin->GetReal("problem", "atm_rho_in");
  atm_rho_out = pin->GetReal("problem", "atm_rho_out");
  atm_band    = pin->GetReal("problem", "atm_band");
  if (!(r_factor_atm >= 1.0)) {
    std::cout << "### FATAL ERROR: r_factor_atm must be >= 1 (atmosphere core must cover "
              << "the ejecta deposition radius r0_ejecta)" << std::endl;
    std::exit(EXIT_FAILURE);
  }
  if (!(atm_band > 0.0)) {
    std::cout << "### FATAL ERROR: atm_band must be > 0"
              << std::endl;
    std::exit(EXIT_FAILURE);
  }
  if (!(atm_rho_in >= atm_rho_out && atm_rho_out >= d_ism_ej && d_ism_ej > 0.0)) {
    std::cout << "### FATAL ERROR: atmosphere densities must satisfy "
              << "atm_rho_in >= atm_rho_out >= d_ism > 0" << std::endl;
    std::exit(EXIT_FAILURE);
  }

  {
    // Reading:
    std::string filename = pin->GetString("problem", "file_path");
    NumericalEjectaData model(filename);
    numerical_data = model.ComputeBlocks();
    kNTheta_ej = model.thsize();
    kNTime_ej = model.tsize();
  }

  // Set an immerse bc that recreate the ejecta.
  user_srcs_func = &SetUserSources;

  // The beta -> c map in SetUserSources holds only for rk1/rk2/rk3
  {
    std::string integ = pin->GetOrAddString("time", "integrator", "rk2");
    stage_time_ok = (integ == "rk1" || integ == "rk2" || integ == "rk3");
    stage_ncycle = -1;
    if (!stage_time_ok && global_variable::my_rank == 0) {
      std::cout << "WARNING: FLRW stage time not implemented for integrator " << integ
                << "; the metric is evaluated at pm->time" << std::endl;
    }
  }

  if (restart) return;

  // Background: broken power-law atmosphere (see AtmDensity) at rest. Its pressure is
  // either p = p_over_rho_ism*rho (fixed p/rho, > 0; not in exact pressure equilibrium
  // where rho falls) or, for p_over_rho_ism <= 0, the uniform radiation pressure of T_ism.
  const Real temp_ism = pin->GetReal("problem", "temp_ism");
  const Real n_ism    = pin->GetOrAddReal("problem", "n_ism", 3.0);
  const Real p_ovr    = pin->GetOrAddReal("problem", "p_over_rho_ism", -1.0);

  // capture variables for the kernel
  auto &indcs = pmy_mesh_->mb_indcs;
  int &is = indcs.is; int &ie = indcs.ie;
  int &js = indcs.js; int &je = indcs.je;
  int &ks = indcs.ks; int &ke = indcs.ke;
  auto &size = pmbp->pmb->mb_size;

  // initialize MHD variables ------------------------------------------------------------
  if (pmbp->pmhd != nullptr) {
    EOS_Data &eos = pmbp->pmhd->peos->eos_data;
    Real gamma = eos.gamma;
    Real gm1 = gamma - 1.0;
    if (pmbp->pcoord->is_dynamical_relativistic) {
      gm1 = 1.0; // DynGRMHD uses pressure, not energy.
    }

    // We convert from cgs to [M] = g, [L] = km, [c] = 1.
    const Real cm_to_km = 1.0e-5;
    const Real c_cgs = units::Units::speed_of_light_cgs;
    const Real g_cm3_to_g_km3 = 1.0/(cm_to_km*cm_to_km*cm_to_km);
    const Real dyne_to_g_km3 = 1/SQR(c_cgs)*g_cm3_to_g_km3;
    const Real pres = units::Units::rad_constant_cgs*pow(temp_ism, 4)/3.0*dyne_to_g_km3;

    const Real r_factor = r_factor_atm;
    const Real r_in    = r_factor*r0_ejecta;  // one-sided transition: [r_in, r_in+atm_band]
    const Real r_out   = r_in + atm_band;
    const Real rho_in  = atm_rho_in;
    const Real rho_out = atm_rho_out;
    const Real d_ism   = d_ism_ej;
    auto& w0_ = pmbp->pmhd->w0;

    par_for("pgen_blast1",DevExeSpace(),0,(pmbp->nmb_thispack-1),ks,ke,js,je,is,ie,
    KOKKOS_LAMBDA(int m,int k,int j,int i) {
      Real &x1min = size.d_view(m).x1min;
      Real &x1max = size.d_view(m).x1max;
      Real x1v = CellCenterX(i-is, indcs.nx1, x1min, x1max);

      Real &x2min = size.d_view(m).x2min;
      Real &x2max = size.d_view(m).x2max;
      Real x2v = CellCenterX(j-js, indcs.nx2, x2min, x2max);

      Real &x3min = size.d_view(m).x3min;
      Real &x3max = size.d_view(m).x3max;
      Real x3v = CellCenterX(k-ks, indcs.nx3, x3min, x3max);

      Real rad = sqrt(SQR(x1v) + SQR(x2v) + SQR(x3v));

      const Real rho = AtmDensity(rad, r_in, r_out, rho_in, rho_out, n_ism, d_ism);
      w0_(m,IDN,k,j,i) = rho;
      w0_(m,IVX,k,j,i) = 0.0;
      w0_(m,IVY,k,j,i) = 0.0;
      w0_(m,IVZ,k,j,i) = 0.0;
      w0_(m,IEN,k,j,i) = ((p_ovr > 0.0) ? p_ovr*rho : pres)/gm1;  // code units, c = 1
    });

    // initialize magnetic fields
    // compute vector potential over all faces
    int ncells1 = (indcs.nx1 > 1)? (indcs.nx1 + 2*(indcs.ng)) : 1;
    int ncells2 = (indcs.nx2 > 1)? (indcs.nx2 + 2*(indcs.ng)) : 1;
    int ncells3 = (indcs.nx3 > 1)? (indcs.nx3 + 2*(indcs.ng)) : 1;
    int nmb = pmbp->nmb_thispack;
    DvceArray4D<Real> a3;
    Kokkos::realloc(a3, nmb,ncells3,ncells2,ncells1);

    int ku = ke;
    if (ncells3 > 1) {
      ku = ke + 1;
    }

    par_for("pgen_potential", DevExeSpace(), 0,nmb-1,ks,ku,js,je+1,is,ie+1,
    KOKKOS_LAMBDA(int m, int k, int j, int i) {
      Real &x1min = size.d_view(m).x1min;
      Real &x1max = size.d_view(m).x1max;
      int nx1 = indcs.nx1;
      Real x1v = CellCenterX(i-is, nx1, x1min, x1max);
      Real x1f = LeftEdgeX(i-is,nx1,x1min,x1max);

      Real &x2min = size.d_view(m).x2min;
      Real &x2max = size.d_view(m).x2max;
      int nx2 = indcs.nx2;
      Real x2v = CellCenterX(j-js, nx2, x2min, x2max);
      Real x2f = LeftEdgeX(j-js,nx2,x2min,x2max);

      Real &x3min = size.d_view(m).x3min;
      Real &x3max = size.d_view(m).x3max;
      int nx3 = indcs.nx3;
      Real x3v = CellCenterX(k-ks, nx3, x3min, x3max);
      Real x3f = LeftEdgeX(k-ks,nx3,x3min,x3max);

      Real dx1 = size.d_view(m).dx1;
      Real dx2 = size.d_view(m).dx2;
      Real dx3 = size.d_view(m).dx3;

      // For now the magnetic field is zero.
      a3(m,k,j,i) = 0.0;
    });


    // initialize magnetic fields
    auto &b0 = pmbp->pmhd->b0;
    par_for("pgen_blast2",DevExeSpace(),0,(pmbp->nmb_thispack-1),ks,ke,js,je,is,ie,
    KOKKOS_LAMBDA(int m, int k, int j, int i) {
      Real dx1 = size.d_view(m).dx1;
      Real dx2 = size.d_view(m).dx2;

      b0.x1f(m,k,j,i) = (a3(m,k,j+1,i) - a3(m,k,j,i))/dx2;
      b0.x2f(m,k,j,i) = -(a3(m,k,j,i+1) - a3(m,k,j,i))/dx1;
      b0.x3f(m,k,j,i) = 0.0;
      if (i==ie) {
        b0.x1f(m,k,j,i+1) = (a3(m,k,j+1,i+1) - a3(m,k,j,i+1))/dx2;
      }
      if (j==je) {
        b0.x2f(m,k,j+1,i) = -(a3(m,k,j+1,i+1) - a3(m,k,j+1,i))/dx1;
      }
      if (k==ke) {b0.x3f(m,k+1,j,i) = 0.0;}
    });

    // Compute cell-centered fields
    auto &bcc_ = pmbp->pmhd->bcc0;
    par_for("pgen_blast3",DevExeSpace(),0,(pmbp->nmb_thispack-1),ks,ke,js,je,is,ie,
    KOKKOS_LAMBDA(int m, int k, int j, int i) {
      // cell-centered fields are simple linear average of face-centered fields
      Real& w_bx = bcc_(m,IBX,k,j,i);
      Real& w_by = bcc_(m,IBY,k,j,i);
      Real& w_bz = bcc_(m,IBZ,k,j,i);
      w_bx = 0.5*(b0.x1f(m,k,j,i) + b0.x1f(m,k,j,i+1));
      w_by = 0.5*(b0.x2f(m,k,j,i) + b0.x2f(m,k,j+1,i));
      w_bz = 0.5*(b0.x3f(m,k,j,i) + b0.x3f(m,k+1,j,i));
    });

    // Convert primitives to conserved
    if (!pmbp->pcoord->is_dynamical_relativistic) {
      pmbp->pmhd->peos->PrimToCons(w0_, bcc_, pmbp->pmhd->u0, is, ie, js, je, ks, ke);
    }
  }  // End initialization MHD variables

  // Initialize ADM variables -----------------------------------------
  if (pmbp->padm != nullptr) {
    pmbp->padm->SetADMVariables(pmbp);
    pmbp->pdyngr->PrimToConInit(is, ie, js, je, ks, ke);
  }

  return;
}

namespace {
//----------------------------------------------------------------------------------------
  void SetADMVariablesToFLRW(MeshBlockPack *pmbp) {
    // Inside an RK stage (same cycle as the last SetUserSources call): stage time.
    // Otherwise (init, restart, AMR after the time increment): pm->time.
    const Real t = (pmbp->pmesh->ncycle == stage_ncycle) ? stage_time
                                                         : pmbp->pmesh->time;
    auto &adm = pmbp->padm->adm;
    auto &size = pmbp->pmb->mb_size;
    auto &indcs = pmbp->pmesh->mb_indcs;
    int is = indcs.is, js = indcs.js, ks = indcs.ks;
    int nmb = pmbp->nmb_thispack;
    int &ng = indcs.ng;
    int n1 = (indcs.nx1 > 1) ? (indcs.nx1 + 2*ng) : 1;
    int n2 = (indcs.nx2 > 1) ? (indcs.nx2 + 2*ng) : 1;
    int n3 = (indcs.nx3 > 1) ? (indcs.nx3 + 2*ng) : 1;

    // Set expanding metric variables for the current mesh time
    const Real t0 = t_exp_max;
    const Real epsilon = epsilon_h0;

    Real x = (t-t0)/(2*epsilon);
    Real y = t0/(2*epsilon);
    Real log_cosh_x = abs(x) + log1p(exp(-2.0*abs(x)));
    Real log_cosh_y = abs(y) + log1p(exp(-2.0*abs(y)));
    Real exponent = h0*t/2 + h0*epsilon*(log_cosh_x - log_cosh_y);
    const Real a = exp(exponent);
    const Real b = h0/2.0*(1+tanh((t-t0)/(2.0*epsilon)));
    // We will construct a switch to let the ejecta expand from the immmerse b.c
    // turning off the expansion before t_exp_max.
    // const Real b = h0/2.0*(1+tanh((t-t0)/(2.0*epsilon)));
    // const Real a = exp(h0*t/2.0)*pow(cosh((t-t0)/(2.0*epsilon))/cosh(t0/(2.0*epsilon)), h0*epsilon);
    // const Real a = 1.0;
    // const Real b = 0.0;

    par_for("update_adm_vars", DevExeSpace(), 0, nmb-1, 0, (n3-1), 0, (n2-1), 0, (n1-1),
    KOKKOS_LAMBDA(int m, int k, int j, int i) {
      Real &x1min = size.d_view(m).x1min;
      Real &x1max = size.d_view(m).x1max;
      Real x1v = CellCenterX(i-is, indcs.nx1, x1min, x1max);

      Real &x2min = size.d_view(m).x2min;
      Real &x2max = size.d_view(m).x2max;
      Real x2v = CellCenterX(j-js, indcs.nx2, x2min, x2max);

      Real &x3min = size.d_view(m).x3min;
      Real &x3max = size.d_view(m).x3max;
      Real x3v = CellCenterX(k-ks, indcs.nx3, x3min, x3max);

      adm.g_dd(m,0,0,k,j,i) = a*a;
      adm.g_dd(m,0,1,k,j,i) = 0.0;
      adm.g_dd(m,0,2,k,j,i) = 0.0;
      adm.g_dd(m,1,1,k,j,i) = a*a;
      adm.g_dd(m,1,2,k,j,i) = 0.0;
      adm.g_dd(m,2,2,k,j,i) = a*a;

      adm.vK_dd(m,0,0,k,j,i) = 0.0;
      adm.vK_dd(m,0,1,k,j,i) = 0.0;
      adm.vK_dd(m,0,2,k,j,i) = 0.0;
      adm.vK_dd(m,1,1,k,j,i) = 0.0;
      adm.vK_dd(m,1,2,k,j,i) = 0.0;
      adm.vK_dd(m,2,2,k,j,i) = 0.0;

      adm.alpha(m,k,j,i) = a;
      adm.beta_u(m,0,k,j,i) = b*x1v;
      adm.beta_u(m,1,k,j,i) = b*x2v;
      adm.beta_u(m,2,k,j,i) = b*x3v;
    });
  }

  void SetNumericalEjecta(Mesh* pm, const Real beta_dt, const bool mask_cone) {

    MeshBlockPack *pmbp = pm->pmb_pack;
    const Real t_code = pmbp->pmesh->time;
    Real tau = pmbp->pmesh->dt;
    //Real tau = beta_dt/10.0;

    auto &indcs = pmbp->pmesh->mb_indcs;
    int is = indcs.is;
    int js = indcs.js;
    int ks = indcs.ks;
    int ie = indcs.ie;
    int je = indcs.je;
    int ke = indcs.ke;
    int nmb = pmbp->nmb_thispack;
    auto &size = pmbp->pmb->mb_size;

    if (pmbp->pmhd != nullptr) {
      EOS_Data &eos = pmbp->pmhd->peos->eos_data;
      Real gamma = eos.gamma;
      DvceArray5D<Real> &u0 = pmbp->pmhd->u0;

      const Real r0 = r0_ejecta;
      const std::vector<Block> h_ejecta = numerical_data;
      const int kNTheta = kNTheta_ej;
      const int kNTime  = kNTime_ej;
      const Real nu_mdot = nu_mdot_ej;
      const Real nu_vel = nu_vel_ej;
      const Real nu_temp = nu_temp_ej;
      const Real delta_mdot = delta_mdot_ej;
      const Real t_start = t_start_num_ej;
      const Real d_ism = d_ism_ej;
      const Real theta_j = theta_j_eng;

      DualArray1D<Real> theta_tm("theta_arr", kNTheta);
      DualArray2D<Real> time_tm("time_arr", kNTheta, kNTime);
      DualArray2D<Real> vel_tm("velocity_arr", kNTheta, kNTime);
      DualArray2D<Real> mdot_tm("mdot_arr", kNTheta, kNTime);
      DualArray2D<Real> temp_tm("temperature_arr", kNTheta, kNTime);

      for (int i = 0; i < kNTheta; i++) {
        theta_tm.h_view(i) = h_ejecta[i].th;
      }

      for (int i = 0; i < kNTheta; i++) {
        for (int j = 0; j < kNTime; j++) {
          time_tm.h_view(i,j)   = h_ejecta[i].time[j];
          vel_tm.h_view(i,j)    = h_ejecta[i].vel[j];
          mdot_tm.h_view(i,j)   = h_ejecta[i].mdot[j];
          temp_tm.h_view(i,j)   = h_ejecta[i].temperature[j];
        }
      }

      theta_tm.template modify<HostMemSpace>();
      theta_tm.template sync<DevExeSpace>();

      time_tm.template modify<HostMemSpace>();
      time_tm.template sync<DevExeSpace>();

      vel_tm.template modify<HostMemSpace>();
      vel_tm.template sync<DevExeSpace>();

      mdot_tm.template modify<HostMemSpace>();
      mdot_tm.template sync<DevExeSpace>();

      temp_tm.template modify<HostMemSpace>();
      temp_tm.template sync<DevExeSpace>(); 

      // Primitives {rho, W v^i, p} at the start of the stage. C2P runs over the ghost
      // zones too, so w0 is valid at the image points (u0 ghosts are stale here, and
      // u0 itself is overwritten by this kernel).
      DvceArray5D<Real> &w0 = pmbp->pmhd->w0;
      const int ng = indcs.ng;
      const int n1 = (indcs.nx1 > 1) ? (indcs.nx1 + 2*ng) : 1;
      const int n2 = (indcs.nx2 > 1) ? (indcs.nx2 + 2*ng) : 1;
      const int n3 = (indcs.nx3 > 1) ? (indcs.nx3 + 2*ng) : 1;

      const Real cm_to_km = 1.0e-5;
      const Real km_to_s = 1.0/(units::Units::speed_of_light_cgs*cm_to_km);
      const Real t_cgs = (t_code - t_start)*km_to_s;
      const bool vol_frac = ibm_vol_frac;

      // Immersed boundary on the r0-sphere (ghost-cell method):
      //  - cells with centre outside r0 are fluid: untouched;
      //  - cells fully inside r0 (all 8 corners inside) are forced to the data at r0;
      //  - cut cells with centre inside r0 are ghost cells: u*_G = 2 u_b - u_I, where
      //    u_b is the data at x_b = r0 rhat and u_I the fluid at the mirror point
      //    x_I = (2 r0 - r) rhat. Done in primitives; falls back to u_b if unphysical.
      par_for("numerical_immerse", DevExeSpace(), 0, nmb-1, ks, ke, js, je, is, ie,
      KOKKOS_LAMBDA(const int m, const int k, const int j, const int i) {
        Real &x1min = size.d_view(m).x1min;
        Real &x1max = size.d_view(m).x1max;
        int nx1 = indcs.nx1;
        Real x1l = LeftEdgeX(i-is, nx1, x1min, x1max);
        Real x1v = CellCenterX(i-is, nx1, x1min, x1max);
        Real x1r = LeftEdgeX(i-is+1, nx1, x1min, x1max);

        Real &x2min = size.d_view(m).x2min;
        Real &x2max = size.d_view(m).x2max;
        int nx2 = indcs.nx2;
        Real x2l = LeftEdgeX(j-js, nx2, x2min, x2max);
        Real x2v = CellCenterX(j-js, nx2, x2min, x2max);
        Real x2r = LeftEdgeX(j-js+1, nx2, x2min, x2max);

        Real &x3min = size.d_view(m).x3min;
        Real &x3max = size.d_view(m).x3max;
        int nx3 = indcs.nx3;
        Real x3l = LeftEdgeX(k-ks, nx3, x3min, x3max);
        Real x3v = CellCenterX(k-ks, nx3, x3min, x3max);
        Real x3r = LeftEdgeX(k-ks+1, nx3, x3min, x3max);

        Real rad = sqrt(SQR(x1v) + SQR(x2v) + SQR(x3v));

        // Fluid cell (or the origin, where rhat is undefined): nothing to do.
        if (rad > r0 || !(rad > 0.0)) return;

        // Unit radial vector; theta is constant along it.
        Real nx = x1v/rad;
        Real ny = x2v/rad;
        Real nz = x3v/rad;
        Real th = acos(fmin(1.0, fmax(-1.0, nz)));

        // Jet cone is handled by SetCentralEngine
        if (mask_cone && (th < theta_j || th > M_PI - theta_j)) return;

        // Boundary (Dirichlet) state at x_b = r0 rhat.
        Real prim_b[5];
        if (!EjectaPrim(theta_tm, time_tm, mdot_tm, vel_tm, temp_tm, nu_mdot, nu_vel,
                        nu_temp, delta_mdot, d_ism, nx, ny, nz, r0, t_cgs, prim_b)) {
          return;
        }

        // Corner test against the level set phi = r^2 - r0^2. The ball is convex, so
        // all 8 corners inside means the whole cell is inside.
        Real phi[8];
        phi[0] = TargetFunction(x1l, x2l, x3l, r0);
        phi[1] = TargetFunction(x1l, x2l, x3r, r0);
        phi[2] = TargetFunction(x1l, x2r, x3l, r0);
        phi[3] = TargetFunction(x1l, x2r, x3r, r0);
        phi[4] = TargetFunction(x1r, x2l, x3l, r0);
        phi[5] = TargetFunction(x1r, x2l, x3r, r0);
        phi[6] = TargetFunction(x1r, x2r, x3l, r0);
        phi[7] = TargetFunction(x1r, x2r, x3r, r0);
        int n_outside = 0;
        for (int n = 0; n < 8; n++) {
          if (phi[n] > 0.0) n_outside += 1;
        }

        Real prim_g[5];
        for (int n = 0; n < 5; n++) prim_g[n] = prim_b[n];

        // Volume fraction of the cell inside r0 (1 for interior cells). Cut cells forced
        // here have their centre inside, so alpha_v lies in [1/2, 1].
        Real alpha_v = 1.0;

        if (n_outside > 0) {
          if (vol_frac) {
            alpha_v = CutCellInsideFraction(nx, ny, nz, r0 - rad, size.d_view(m).dx1,
                                            size.d_view(m).dx2, size.d_view(m).dx3);
          }

          // Cut cell: mirror the fluid state at the image point through x_b.
          Real r_img = 2.0*r0 - rad;

          // Image state: trilinear interpolation of w0 = {rho, W v^i, p} at the mirror
          // point x_I = (2 r0 - r) rhat. The cell centre of array index ii is
          // x1min + (ii - is + 0.5)*dx1, so f1 below is the fractional array index of
          // x_I. Since |x_I - x_c| <= sqrt(3)*dx, the stencil lies within the ghost
          // zones (ng >= 2); the clamp only guards the array bounds.
          Real f1 = (r_img*nx - x1min)/size.d_view(m).dx1 - 0.5 + is;
          Real f2 = (r_img*ny - x2min)/size.d_view(m).dx2 - 0.5 + js;
          Real f3 = (r_img*nz - x3min)/size.d_view(m).dx3 - 0.5 + ks;
          int i0 = static_cast<int>(floor(f1));
          int j0 = static_cast<int>(floor(f2));
          int k0 = static_cast<int>(floor(f3));
          i0 = (i0 < 0) ? 0 : ((i0 > n1-2) ? n1-2 : i0);
          j0 = (j0 < 0) ? 0 : ((j0 > n2-2) ? n2-2 : j0);
          k0 = (k0 < 0) ? 0 : ((k0 > n3-2) ? n3-2 : k0);
          // Interpolation weights in [0,1] along each direction
          Real a1 = fmin(fmax(f1 - i0, 0.0), 1.0);
          Real a2 = fmin(fmax(f2 - j0, 0.0), 1.0);
          Real a3 = fmin(fmax(f3 - k0, 0.0), 1.0);

          Real prim_i[5];
          const int vars[5] = {IDN, IVX, IVY, IVZ, IPR};
          for (int n = 0; n < 5; n++) {
            const int v = vars[n];
            // Interpolate along x1 on the four x1-edges of the stencil ...
            Real c00 = (1.0-a1)*w0(m,v,k0  ,j0  ,i0) + a1*w0(m,v,k0  ,j0  ,i0+1);
            Real c10 = (1.0-a1)*w0(m,v,k0  ,j0+1,i0) + a1*w0(m,v,k0  ,j0+1,i0+1);
            Real c01 = (1.0-a1)*w0(m,v,k0+1,j0  ,i0) + a1*w0(m,v,k0+1,j0  ,i0+1);
            Real c11 = (1.0-a1)*w0(m,v,k0+1,j0+1,i0) + a1*w0(m,v,k0+1,j0+1,i0+1);
            // ... then along x2, then along x3
            Real c0 = (1.0-a2)*c00 + a2*c10;
            Real c1 = (1.0-a2)*c01 + a2*c11;
            prim_i[n] = (1.0-a3)*c0 + a3*c1;
          }
          Real prim_m[5];
          bool ok = true;
          for (int n = 0; n < 5; n++) {
            prim_m[n] = 2.0*prim_b[n] - prim_i[n];
            if (!Kokkos::isfinite(prim_m[n])) ok = false;
          }
          if (ok && prim_m[0] >= d_ism && prim_m[4] > 0.0) {
            for (int n = 0; n < 5; n++) prim_g[n] = prim_m[n];
          }
        }

        Real u_eq[5];
        PrimToConsFlat(prim_g, gamma, u_eq);

        // Relaxation towards u*, weighted by the inside volume fraction of the cell.
        const Real fac = alpha_v*beta_dt/tau;
        u0(m,IDN,k,j,i) += -(u0(m,IDN,k,j,i) - u_eq[0])*fac;
        u0(m,IM1,k,j,i) += -(u0(m,IM1,k,j,i) - u_eq[1])*fac;
        u0(m,IM2,k,j,i) += -(u0(m,IM2,k,j,i) - u_eq[2])*fac;
        u0(m,IM3,k,j,i) += -(u0(m,IM3,k,j,i) - u_eq[3])*fac;
        u0(m,IEN,k,j,i) += -(u0(m,IEN,k,j,i) - u_eq[4])*fac;
      });
    }
  }
 
  void SetCentralEngine(Mesh* pm, const Real beta_dt) {
    // This is where we would set the source terms for the central engine, if we wanted to.
    if (!set_eng) {
      return;
    }

    MeshBlockPack *pmbp = pm->pmb_pack;
    Real tau = pmbp->pmesh->dt; 
    // Real tau = beta_dt/10.0;
    auto &indcs = pmbp->pmesh->mb_indcs;
    int is = indcs.is;
    int js = indcs.js;
    int ks = indcs.ks;
    int ie = indcs.ie;
    int je = indcs.je;
    int ke = indcs.ke;
    int nmb1 = pmbp->nmb_thispack - 1;
    auto &size = pmbp->pmb->mb_size; 

    if (pmbp->pmhd != nullptr) {
      EOS_Data &eos = pmbp->pmhd->peos->eos_data;
      Real gamma = eos.gamma;
      DvceArray5D<Real> &u0 = pmbp->pmhd->u0;

      // Primitives {rho, W v^i, p} at the start of the stage, valid in the ghost zones
      // (see SetNumericalEjecta).
      DvceArray5D<Real> &w0 = pmbp->pmhd->w0;
      const int ng = indcs.ng;
      const int n1 = (indcs.nx1 > 1) ? (indcs.nx1 + 2*ng) : 1;
      const int n2 = (indcs.nx2 > 1) ? (indcs.nx2 + 2*ng) : 1;
      const int n3 = (indcs.nx3 > 1) ? (indcs.nx3 + 2*ng) : 1;

      const Real r0 = r0_ejecta;
      const Real theta_j = theta_j_eng;
      const Real d_ism = d_ism_ej;

      // Engine state on the sphere (cgs -> [M] = g, [L] = km, [c] = 1). It does not
      // depend on position except through the direction of the velocity, so the same
      // state is used in the interior and at the boundary point x_b = r0 rhat.
      const Real cm_to_km = 1.0e-5;
      const Real km_to_cm = 1.0/cm_to_km;
      const Real c_cgs = units::Units::speed_of_light_cgs;
      const Real g_cm3_to_g_km3 = 1.0/(cm_to_km*cm_to_km*cm_to_km);
      const Real dyne_to_g_km3 = 1.0/SQR(c_cgs)*g_cm3_to_g_km3;

      const Real vr = vr_eng;                  // already in units of c
      const Real w_eng = 1.0/sqrt(1.0 - SQR(vr));
      const Real h_eng = Gamma_inf_eng/w_eng;
      Real den_cgs = Lj_eng/(2.0*M_PI*(1.0 - cos(theta_j))*SQR(r0*km_to_cm)*(vr*c_cgs)
                     *SQR(w_eng)*h_eng*SQR(c_cgs));
      const Real den_eng  = den_cgs*g_cm3_to_g_km3;
      const Real pres_eng = (gamma - 1.0)/gamma*(h_eng - 1.0)*den_cgs*SQR(c_cgs)
                            *dyne_to_g_km3;
      const Real wv_eng = w_eng*vr;
      const bool vol_frac = ibm_vol_frac;

      // Immersed boundary inside the jet cone, same scheme as SetNumericalEjecta:
      //  - cells with centre outside r0 are fluid: untouched;
      //  - cells fully inside r0 are forced to the engine state;
      //  - cut cells with centre inside r0 get u*_G = 2 u_b - u_I (primitives), with
      //    the image point x_I = (2 r0 - r) rhat; fallback to u_b if unphysical.
      par_for("central_engine", DevExeSpace(), 0, nmb1, ks, ke, js, je, is, ie,
      KOKKOS_LAMBDA(const int m, const int k, const int j, const int i) {
        Real &x1min = size.d_view(m).x1min;
        Real &x1max = size.d_view(m).x1max;
        int nx1 = indcs.nx1;
        Real x1l = LeftEdgeX(i-is, nx1, x1min, x1max);
        Real x1v = CellCenterX(i-is, nx1, x1min, x1max);
        Real x1r = LeftEdgeX(i-is+1, nx1, x1min, x1max);

        Real &x2min = size.d_view(m).x2min;
        Real &x2max = size.d_view(m).x2max;
        int nx2 = indcs.nx2;
        Real x2l = LeftEdgeX(j-js, nx2, x2min, x2max);
        Real x2v = CellCenterX(j-js, nx2, x2min, x2max);
        Real x2r = LeftEdgeX(j-js+1, nx2, x2min, x2max);

        Real &x3min = size.d_view(m).x3min;
        Real &x3max = size.d_view(m).x3max;
        int nx3 = indcs.nx3;
        Real x3l = LeftEdgeX(k-ks, nx3, x3min, x3max);
        Real x3v = CellCenterX(k-ks, nx3, x3min, x3max);
        Real x3r = LeftEdgeX(k-ks+1, nx3, x3min, x3max);

        Real rad = sqrt(SQR(x1v) + SQR(x2v) + SQR(x3v));

        // Fluid cell (or the origin, where rhat is undefined): nothing to do.
        if (rad > r0 || !(rad > 0.0)) return;

        Real nx = x1v/rad;
        Real ny = x2v/rad;
        Real nz = x3v/rad;
        Real th = acos(fmin(1.0, fmax(-1.0, nz)));

        // Only the jet cone (both hemispheres); the rest is SetNumericalEjecta.
        if (!(th < theta_j || th > M_PI - theta_j)) return;

        // Boundary (Dirichlet) state at x_b = r0 rhat: radial engine outflow.
        Real prim_b[5];
        prim_b[0] = den_eng;
        prim_b[1] = wv_eng*nx;
        prim_b[2] = wv_eng*ny;
        prim_b[3] = wv_eng*nz;
        prim_b[4] = pres_eng;

        // Corner test against the level set phi = r^2 - r0^2.
        Real phi[8];
        phi[0] = TargetFunction(x1l, x2l, x3l, r0);
        phi[1] = TargetFunction(x1l, x2l, x3r, r0);
        phi[2] = TargetFunction(x1l, x2r, x3l, r0);
        phi[3] = TargetFunction(x1l, x2r, x3r, r0);
        phi[4] = TargetFunction(x1r, x2l, x3l, r0);
        phi[5] = TargetFunction(x1r, x2l, x3r, r0);
        phi[6] = TargetFunction(x1r, x2r, x3l, r0);
        phi[7] = TargetFunction(x1r, x2r, x3r, r0);
        int n_outside = 0;
        for (int n = 0; n < 8; n++) {
          if (phi[n] > 0.0) n_outside += 1;
        }

        Real prim_g[5];
        for (int n = 0; n < 5; n++) prim_g[n] = prim_b[n];

        // Volume fraction of the cell inside r0 (1 for interior cells). Cut cells forced
        // here have their centre inside, so alpha_v lies in [1/2, 1].
        Real alpha_v = 1.0;

        if (n_outside > 0) {
          if (vol_frac) {
            alpha_v = CutCellInsideFraction(nx, ny, nz, r0 - rad, size.d_view(m).dx1,
                                            size.d_view(m).dx2, size.d_view(m).dx3);
          }

          // Cut cell: mirror the fluid state at the image point through x_b.
          Real r_img = 2.0*r0 - rad;

          // Image state: trilinear interpolation of w0 = {rho, W v^i, p} at the mirror
          // point x_I = (2 r0 - r) rhat. The cell centre of array index ii is
          // x1min + (ii - is + 0.5)*dx1, so f1 below is the fractional array index of
          // x_I. Since |x_I - x_c| <= sqrt(3)*dx, the stencil lies within the ghost
          // zones (ng >= 2); the clamp only guards the array bounds.
          Real f1 = (r_img*nx - x1min)/size.d_view(m).dx1 - 0.5 + is;
          Real f2 = (r_img*ny - x2min)/size.d_view(m).dx2 - 0.5 + js;
          Real f3 = (r_img*nz - x3min)/size.d_view(m).dx3 - 0.5 + ks;
          int i0 = static_cast<int>(floor(f1));
          int j0 = static_cast<int>(floor(f2));
          int k0 = static_cast<int>(floor(f3));
          i0 = (i0 < 0) ? 0 : ((i0 > n1-2) ? n1-2 : i0);
          j0 = (j0 < 0) ? 0 : ((j0 > n2-2) ? n2-2 : j0);
          k0 = (k0 < 0) ? 0 : ((k0 > n3-2) ? n3-2 : k0);
          // Interpolation weights in [0,1] along each direction
          Real a1 = fmin(fmax(f1 - i0, 0.0), 1.0);
          Real a2 = fmin(fmax(f2 - j0, 0.0), 1.0);
          Real a3 = fmin(fmax(f3 - k0, 0.0), 1.0);

          Real prim_i[5];
          const int vars[5] = {IDN, IVX, IVY, IVZ, IPR};
          for (int n = 0; n < 5; n++) {
            const int v = vars[n];
            // Interpolate along x1 on the four x1-edges of the stencil ...
            Real c00 = (1.0-a1)*w0(m,v,k0  ,j0  ,i0) + a1*w0(m,v,k0  ,j0  ,i0+1);
            Real c10 = (1.0-a1)*w0(m,v,k0  ,j0+1,i0) + a1*w0(m,v,k0  ,j0+1,i0+1);
            Real c01 = (1.0-a1)*w0(m,v,k0+1,j0  ,i0) + a1*w0(m,v,k0+1,j0  ,i0+1);
            Real c11 = (1.0-a1)*w0(m,v,k0+1,j0+1,i0) + a1*w0(m,v,k0+1,j0+1,i0+1);
            // ... then along x2, then along x3
            Real c0 = (1.0-a2)*c00 + a2*c10;
            Real c1 = (1.0-a2)*c01 + a2*c11;
            prim_i[n] = (1.0-a3)*c0 + a3*c1;
          }
          Real prim_m[5];
          bool ok = true;
          for (int n = 0; n < 5; n++) {
            prim_m[n] = 2.0*prim_b[n] - prim_i[n];
            if (!Kokkos::isfinite(prim_m[n])) ok = false;
          }
          if (ok && prim_m[0] >= d_ism && prim_m[4] > 0.0) {
            for (int n = 0; n < 5; n++) prim_g[n] = prim_m[n];
          }
        }

        Real u_eq[5];
        PrimToConsFlat(prim_g, gamma, u_eq);

        // Relaxation towards u*, weighted by the inside volume fraction of the cell.
        const Real fac = alpha_v*beta_dt/tau;
        u0(m,IDN,k,j,i) += -(u0(m,IDN,k,j,i) - u_eq[0])*fac;
        u0(m,IM1,k,j,i) += -(u0(m,IM1,k,j,i) - u_eq[1])*fac;
        u0(m,IM2,k,j,i) += -(u0(m,IM2,k,j,i) - u_eq[2])*fac;
        u0(m,IM3,k,j,i) += -(u0(m,IM3,k,j,i) - u_eq[3])*fac;
        u0(m,IEN,k,j,i) += -(u0(m,IEN,k,j,i) - u_eq[4])*fac;
      });
    }
    return;
  }

  void SetPulsarWind(Mesh *pm, const Real beta_dt) {

    if (!set_wind) {
      return;
    }

    MeshBlockPack *pmbp = pm->pmb_pack;
    Real tau = pmbp->pmesh->dt; 
    //Real tau = beta_dt/10.0;
    const Real t_code = pmbp->pmesh->time; 
    auto &indcs = pmbp->pmesh->mb_indcs;
    int is = indcs.is;
    int js = indcs.js;
    int ks = indcs.ks;
    int ie = indcs.ie;
    int je = indcs.je;
    int ke = indcs.ke;
    int nmb1 = pmbp->nmb_thispack - 1;
    auto &size = pmbp->pmb->mb_size; 

    if (pmbp->pmhd != nullptr) {
      EOS_Data &eos = pmbp->pmhd->peos->eos_data;
      Real gamma = eos.gamma;
      DvceArray5D<Real> &u0 = pmbp->pmhd->u0;

      const Real B_star = B_star_wind;
      const Real R_star = R_star_wind;
      const Real P_star = P_star_wind;
      const Real w_eq = w_eq_wind;
      const Real u_wind = u_w_wind; 
      const Real sigma_w = sigma_w_wind; 
      const Real r0 = r0_ejecta;
      const Real vr = sqrt(SQR(w_eq) - 1.0)/w_eq;
      const Real epsilon_tol = epsilon_tol_ej;  
      const Real mask_tol = mask_tol_ej;

      par_for("central_engine", DevExeSpace(), 0, nmb1, ks, ke, js, je, is, ie,
      KOKKOS_LAMBDA(const int m, const int k, const int j, const int i) {
        
        Real &x1min = size.d_view(m).x1min;
        Real &x1max = size.d_view(m).x1max;
        Real x1v = CellCenterX(i-is, indcs.nx1, x1min, x1max);

        Real &x2min = size.d_view(m).x2min;
        Real &x2max = size.d_view(m).x2max;
        Real x2v = CellCenterX(j-js, indcs.nx2, x2min, x2max);

        Real &x3min = size.d_view(m).x3min;
        Real &x3max = size.d_view(m).x3max;
        Real x3v = CellCenterX(k-ks, indcs.nx3, x3min, x3max);

        Real dx1 = size.d_view(m).dx1;
        Real dx2 = size.d_view(m).dx2;
        Real dx3 = size.d_view(m).dx3;
        Real dl = Kokkos::min(dx1, Kokkos::min(dx2, dx3));

        Real rad = sqrt(SQR(x1v) + SQR(x2v) + SQR(x3v));
        Real r_cil = sqrt(SQR(x1v) + SQR(x2v));

        Real band = epsilon_tol * dl;
        Real epsilon_frac = TransitionEpsilon(band, r0, rad);

        if (epsilon_frac > mask_tol) {
    
          Real den;
          Real wvx;
          Real wvy;
          Real wvz;
          Real pres;

          // Check units here, and finally at wind
          const Real cm_to_km = 1.0e-5;
          const Real km_to_cm = 1/cm_to_km;
          const Real c_cgs = units::Units::speed_of_light_cgs;
          const Real s_to_km = c_cgs * cm_to_km;
          const Real km_to_s = 1/s_to_km;  
          const Real a_cgs = units::Units::rad_constant_cgs;

          den = den_eq(B_star, R_star, P_star, r0, w_eq, sigma_w);
          Real e_den = 3.0*u_wind/(4.0*M_PI*Kokkos::pow(r0*km_to_cm, 3));
          pres = e_den*(gamma - 1.0);

          // Change of units from cgs to code:
          const Real g_cm3_to_g_km3 = 1.0/(cm_to_km*cm_to_km*cm_to_km);
          const Real dyne_to_g_km3 = 1/SQR(c_cgs)*g_cm3_to_g_km3;

          den *= g_cm3_to_g_km3;
          pres *= dyne_to_g_km3;
         
          Real h = 1.0 + gamma/(gamma-1.0) * pres/den;
          if (r_cil == 0) {
            wvx = 0.0;
            wvy = 0.0;
            wvz = w_eq*vr*x3v/rad;
          } else {
            wvx = w_eq*vr*x1v/rad;
            wvy = w_eq*vr*x2v/rad;
            wvz = w_eq*vr*x3v/rad;
          }

          // We will use the Lorentz values of br and bphi to compute the pressure.
          // Since the pressure is an scalar, and no further corrections are needed.
          Real u0_orig[5];
          u0_orig[0] = u0(m,IDN,k,j,i);
          u0_orig[1] = u0(m,IM1,k,j,i);
          u0_orig[2] = u0(m,IM2,k,j,i);
          u0_orig[3] = u0(m,IM3,k,j,i);
          u0_orig[4] = u0(m,IEN,k,j,i);

          // Check ideal_grmhd.cpp for the correct routine to make the prim to cons, conversion
          Real u0_eq[5];
          u0_eq[0] = den*w_eq;
          u0_eq[1] = den*h*w_eq*wvx; 
          u0_eq[2] = den*h*w_eq*wvy; 
          u0_eq[3] = den*h*w_eq*wvz; 
          u0_eq[4] = den*h*w_eq*w_eq - pres  - w_eq*den;

          u0(m,IDN,k,j,i) += -(u0_orig[0] - u0_eq[0])*beta_dt*epsilon_frac/tau;
          u0(m,IM1,k,j,i) += -(u0_orig[1] - u0_eq[1])*beta_dt*epsilon_frac/tau;
          u0(m,IM2,k,j,i) += -(u0_orig[2] - u0_eq[2])*beta_dt*epsilon_frac/tau;
          u0(m,IM3,k,j,i) += -(u0_orig[3] - u0_eq[3])*beta_dt*epsilon_frac/tau;
          u0(m,IEN,k,j,i) += -(u0_orig[4] - u0_eq[4])*beta_dt*epsilon_frac/tau;
          // u0(m,IDN,k,j,i) = u0_eq[0] + (u0_orig[0] - u0_eq[0])*exp(-epsilon_frac*beta_dt/tau);
          // u0(m,IM1,k,j,i) = u0_eq[1] + (u0_orig[1] - u0_eq[1])*exp(-epsilon_frac*beta_dt/tau);
          // u0(m,IM2,k,j,i) = u0_eq[2] + (u0_orig[2] - u0_eq[2])*exp(-epsilon_frac*beta_dt/tau);
          // u0(m,IM3,k,j,i) = u0_eq[3] + (u0_orig[3] - u0_eq[3])*exp(-epsilon_frac*beta_dt/tau);
          // u0(m,IEN,k,j,i) = u0_eq[4] + (u0_orig[4] - u0_eq[4])*exp(-epsilon_frac*beta_dt/tau);  
        }
      });
    } 
    return;
  }


  void SetUserSources(Mesh* pm, const Real bdt) {
    // Stage time for SetADMVariablesToFLRW, called later in this stage. The source terms
    // below keep using pm->time.
    if (stage_time_ok) {
      // bdt = beta*dt and 0.25*dt are exact power-of-2 scalings of dt, so for rk3
      // stage 2 they agree bit for bit; a tolerance of one ulp of dt is ample.
      const Real tol = std::numeric_limits<Real>::epsilon()*pm->dt;
      const Real c = (fabs(bdt - 0.25*pm->dt) <= tol) ? 0.5 : 1.0;
      stage_time = pm->time + c*pm->dt;
      stage_ncycle = pm->ncycle;
    }

    const Real t = pm->time;
    Real t_ce_end = t_ce_start;
    // Check in here, there is a grotesque bug
    if (set_eng) {
      t_ce_end += t_eng;
    } else if (set_wind) {
      t_ce_end += t_wind;
    }

    const bool ej_active = (t >= t_start_num_ej && t < t_num);
    const bool ce_active = (t >= t_ce_start && t < t_ce_end);

    if (ej_active) {
      SetNumericalEjecta(pm, bdt, set_eng && ce_active);
    }

    if (ce_active) {
      if(set_eng) {
        SetCentralEngine(pm, bdt);
      } else if (set_wind) {
        SetPulsarWind(pm, bdt);
      }
    }

    return;
  }
}
