// C interface to a crystal plasticity constitutive model loaded at run time from a shared library
#ifndef PRISMS_EXTERNAL_CP_H
#define PRISMS_EXTERNAL_CP_H

/*
 * Lifecycle
 *   1. The host loads the library named in the deck and calls prisms_ecp_version() on every MPI
 *      rank. It refuses the library, naming both numbers, unless the result equals the host's
 *      PRISMS_ECP_VERSION.
 *   2. prisms_ecp_init_phase() runs once per phase on every rank, before increment 0, with the
 *      same inputs on every rank. A FAIL stops the run on every rank together. The host adds the
 *      phase number to the message.
 *   3. prisms_ecp_update() runs once per quadrature point per constitutive evaluation, on the
 *      rank that owns the point. A FAIL aborts that rank; a WARN is printed on that rank. The host
 *      adds the cell and quadrature point to the message.
 *
 * Rules for the plug-in
 *   - It exports exactly the three functions declared below (build with -fvisibility=hidden and
 *     a linker version script listing them).
 *   - Each function returns a prisms_ecp_status. On WARN or FAIL it writes a NUL-terminated
 *     message of at most PRISMS_ECP_MESSAGE_CAPACITY bytes, including the NUL, into the
 *     host-owned message buffer.
 *   - It must not throw, call exit() or abort(), or use MPI. Nothing allocated by the plug-in
 *     crosses this interface, and it keeps no pointer to host memory after a call returns.
 *   - It keeps no state between calls outside the host-owned arrays below: the same inputs give
 *     the same outputs, so the host may repeat a call (line-search retry, step cut) at any time.
 *   - Units are those of the deck; the host converts nothing.
 *   - The host's own twinning (twin systems, reorientation, twin outputs) is not part of this
 *     interface; the host refuses decks that enable it. A plug-in may model twinning in its own
 *     state variables.
 *
 * Array layout: every array is double, row-major. A 3x3 tensor A is A[3*i + j] = A_ij. An
 * n x 3 list of vectors v is v[3*a + i]. The tangent is
 * dPdF[27*i + 9*j + 3*k + l] = dPK1_ij/dF_kl.
 * These are the memory layouts of deal.II's FullMatrix<double> and Tensor<4,3,double>.
 */

#ifdef __cplusplus
extern "C" {
#endif

/* Bumped on any change to this file that alters the binary interface. */
#define PRISMS_ECP_VERSION 1

#define PRISMS_ECP_MESSAGE_CAPACITY 1024
#define PRISMS_ECP_MODEL_DATA_CAPACITY 64

#if defined(__GNUC__)
#define PRISMS_ECP_EXPORT __attribute__((visibility("default")))
#else
#define PRISMS_ECP_EXPORT
#endif

enum prisms_ecp_status
{
  PRISMS_ECP_OK = 0,
  PRISMS_ECP_WARN = 1, /* results are valid; the host prints the message */
  PRISMS_ECP_FAIL = 2  /* results are invalid; the host stops */
};

/* One phase. The host fills the inputs; prisms_ecp_init_phase() fills the rest. Every pointer
 * stays valid, unchanged, for the whole run. */
struct prisms_ecp_phase
{
  const char *model;       /* model name from the deck */
  const char *options;     /* options string from the deck, passed through unchanged; the
                              plug-in defines its syntax and refuses what it cannot parse */
  unsigned int n_constants;
  const double *constants; /* n_constants: this phase's material constants */
  unsigned int n_state;    /* state variables this phase declares in the deck; the update's
                              state arrays hold at least this many (sized for the phase that
                              declares the most, and at least 1) */
  unsigned int n_slip;
  const double *slip_directions; /* n_slip x 3, crystal frame */
  const double *slip_normals;    /* n_slip x 3, crystal frame */
  const double *stiffness;       /* 6x6 elastic stiffness, crystal frame, Voigt order
                                    11, 22, 33, 23, 13, 12, as given in the deck */

  /* Written by prisms_ecp_init_phase(), read-only afterwards. */
  unsigned int n_outputs; /* accumulated outputs per point, written to the output files; a row
                             is zero-padded to the largest n_outputs of any phase */
  unsigned int n_scratch; /* scratch doubles per point */
  double model_data[PRISMS_ECP_MODEL_DATA_CAPACITY]; /* the plug-in's per-phase values, e.g.
                                                        parsed options */
};

/* One quadrature point. Unsuffixed inputs are the values committed at the end of the previous
 * increment, so at the start of this one; an _end suffix marks a value at the end of this
 * increment. No output array aliases an input array. */
struct prisms_ecp_point
{
  const double *F_end;          /* 3x3 deformation gradient at the end of the increment */
  const double *Fe;             /* 3x3 elastic part */
  const double *Fp;             /* 3x3 plastic part */
  const double *rotation;       /* 3x3 crystal-to-sample rotation: v_sample = R v_crystal */
  const double *state;          /* n_state; initial values from the deck */
  const double *outputs;        /* n_outputs; initially zero */
  const double *slip_fractions; /* n_slip accumulated |slip|; initially zero */
  double time_start;            /* time at the start of the increment */
  double dt;                    /* increment length */

  double *PK1;                /* 3x3 first Piola-Kirchhoff stress */
  double *dPdF;               /* 81, or NULL. Non-NULL requests the tangent, and the plug-in
                                 then writes all 81 entries on every OK or WARN return */
  double *cauchy;             /* 3x3 Cauchy stress */
  double *Fe_end;             /* 3x3 */
  double *Fp_end;             /* 3x3 */
  double *state_end;          /* n_state */
  double *outputs_end;        /* n_outputs */
  double *slip_fractions_end; /* n_slip */
  double step_cut;            /* reserved for a model to set nonzero, asking for the increment
                                 to be retried with a smaller dt. The host sets it to 0 before
                                 each call; this host does not honor a step-cut request, and a
                                 nonzero value on return is FAIL */

  /* n_scratch doubles owned by the host, one block per point, zero when allocated. The plug-in
   * may cache values derived only from this point's inputs here; its results must be the same
   * whether the block is zero or holds what an earlier call at this point left. */
  double *scratch;
};

/* Returns the PRISMS_ECP_VERSION the plug-in was compiled with. */
PRISMS_ECP_EXPORT int prisms_ecp_version(void);

/* Validates the phase's model, options, constants and n_state, and sets n_outputs, n_scratch and
 * model_data. Must depend only on the phase's inputs, so every rank returns the same result. A
 * WARN here is printed once, by rank 0. */
PRISMS_ECP_EXPORT int prisms_ecp_init_phase(struct prisms_ecp_phase *phase, char *message);

/* Integrates the model over one increment at one point. On OK or WARN every output array is
 * written in full; on FAIL the outputs are undefined and the host does not read them. */
PRISMS_ECP_EXPORT int prisms_ecp_update(const struct prisms_ecp_phase *phase,
                                        struct prisms_ecp_point *point, char *message);

#ifdef __cplusplus
}
#endif

#endif
