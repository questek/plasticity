/*
 * Reference external constitutive model for PRISMS-Plasticity: anisotropic St. Venant-Kirchhoff
 * elasticity with no plasticity, implementing include/prisms_external_cp.h. It uses each part of
 * the interface a real model needs: the model name, an options string, a state variable, an
 * output, a value cached in the scratch block, and the exact tangent.
 *
 * Deck keys (see applications/crystalPlasticity/fcc/simpleTension_ExternalElastic/prm.prm):
 *   External Constitutive Model    elastic
 *   External Constitutive Options  empty, or any of the following, separated by spaces or commas:
 *                                    fail_at=<t>  return FAIL in the increment that contains time t
 *                                    warn_at=<t>  return WARN in the increment that contains time t
 *   User Material State Variables  at least 1; the first is the largest elastic energy density
 *                                  reached so far, any others are carried unchanged
 * Output: one value per quadrature point, the elastic energy density S:E/2.
 */
#include <stdio.h>
#include <string.h>

#include "prisms_external_cp.h"

/* Layout of prisms_ecp_phase.model_data */
enum { FAIL_SET, FAIL_AT, WARN_SET, WARN_AT };

/* Layout of the scratch block: the rotation the cached stiffness was computed for, then the
 * stiffness tensor in the sample frame */
enum { SCRATCH_ROTATION = 0, SCRATCH_STIFFNESS = 9, SCRATCH_SIZE = 9 + 81 };

/* Voigt index of the tensor index pair (i, j), in the order 11, 22, 33, 23, 13, 12 */
static const int voigt[3][3] = {{0, 5, 4}, {5, 1, 3}, {4, 3, 2}};

int prisms_ecp_version(void)
{
  return PRISMS_ECP_VERSION;
}

int prisms_ecp_init_phase(struct prisms_ecp_phase *phase, char *message)
{
  if (strcmp(phase->model, "elastic") != 0) {
    snprintf(message, PRISMS_ECP_MESSAGE_CAPACITY,
             "this library implements the model 'elastic', not '%s'", phase->model);
    return PRISMS_ECP_FAIL;
  }

  phase->model_data[FAIL_SET] = 0.0;
  phase->model_data[WARN_SET] = 0.0;
  for (const char *s = phase->options;;) {
    s += strspn(s, " ,\t");
    const size_t length = strcspn(s, " ,\t");
    if (length == 0)
      break;
    double value;
    int used = 0;
    if (sscanf(s, "fail_at=%lf%n", &value, &used) == 1 && (size_t)used == length) {
      phase->model_data[FAIL_SET] = 1.0;
      phase->model_data[FAIL_AT] = value;
    } else if (sscanf(s, "warn_at=%lf%n", &value, &used) == 1 && (size_t)used == length) {
      phase->model_data[WARN_SET] = 1.0;
      phase->model_data[WARN_AT] = value;
    } else {
      snprintf(message, PRISMS_ECP_MESSAGE_CAPACITY,
               "unknown option '%.*s'; expected fail_at=<time> or warn_at=<time>", (int)length, s);
      return PRISMS_ECP_FAIL;
    }
    s += length;
  }

  if (phase->n_state < 1) {
    snprintf(message, PRISMS_ECP_MESSAGE_CAPACITY,
             "needs at least 1 state variable (the largest elastic energy density), but the deck "
             "declares %u", phase->n_state);
    return PRISMS_ECP_FAIL;
  }

  phase->n_outputs = 1;
  phase->n_scratch = SCRATCH_SIZE;

  if (phase->n_constants > 0) {
    snprintf(message, PRISMS_ECP_MESSAGE_CAPACITY,
             "ignores its %u User Material Constants; the elastic constants come from the "
             "Elastic Stiffness rows", phase->n_constants);
    return PRISMS_ECP_WARN;
  }
  return PRISMS_ECP_OK;
}

/* True when time t lies in the increment [time, time + dt) */
static int in_increment(const struct prisms_ecp_point *point, double t)
{
  return point->time_start <= t && t < point->time_start + point->dt;
}

/* The stiffness tensor C_ijkl in the sample frame, cached in the scratch block per rotation */
static const double *sample_stiffness(const struct prisms_ecp_phase *phase,
                                      const struct prisms_ecp_point *point)
{
  const double *R = point->rotation;
  double *C = point->scratch + SCRATCH_STIFFNESS;

  if (memcmp(point->scratch + SCRATCH_ROTATION, R, 9 * sizeof(double)) == 0)
    return C;

  /* C_ijkl = R_ia R_jb R_kc R_ld C'_abcd, with C' the crystal-frame tensor from the Voigt matrix */
  for (int i = 0; i < 3; i++)
    for (int j = 0; j < 3; j++)
      for (int k = 0; k < 3; k++)
        for (int l = 0; l < 3; l++) {
          double sum = 0.0;
          for (int a = 0; a < 3; a++)
            for (int b = 0; b < 3; b++)
              for (int c = 0; c < 3; c++)
                for (int d = 0; d < 3; d++)
                  sum += R[3 * i + a] * R[3 * j + b] * R[3 * k + c] * R[3 * l + d] *
                         phase->stiffness[6 * voigt[a][b] + voigt[c][d]];
          C[27 * i + 9 * j + 3 * k + l] = sum;
        }
  memcpy(point->scratch + SCRATCH_ROTATION, R, 9 * sizeof(double));
  return C;
}

static double determinant(const double *A)
{
  return A[0] * (A[4] * A[8] - A[5] * A[7]) - A[1] * (A[3] * A[8] - A[5] * A[6]) +
         A[2] * (A[3] * A[7] - A[4] * A[6]);
}

int prisms_ecp_update(const struct prisms_ecp_phase *phase, struct prisms_ecp_point *point,
                      char *message)
{
  if (phase->model_data[FAIL_SET] != 0.0 && in_increment(point, phase->model_data[FAIL_AT])) {
    snprintf(message, PRISMS_ECP_MESSAGE_CAPACITY,
             "fail_at=%g lies in this increment (time %g to %g)", phase->model_data[FAIL_AT],
             point->time_start, point->time_start + point->dt);
    return PRISMS_ECP_FAIL;
  }

  /* B = Fp^-1 and Fe = F B; Fp does not evolve */
  const double *Fp = point->Fp;
  const double detFp = determinant(Fp);
  double B[9];
  B[0] = (Fp[4] * Fp[8] - Fp[5] * Fp[7]) / detFp;
  B[1] = (Fp[2] * Fp[7] - Fp[1] * Fp[8]) / detFp;
  B[2] = (Fp[1] * Fp[5] - Fp[2] * Fp[4]) / detFp;
  B[3] = (Fp[5] * Fp[6] - Fp[3] * Fp[8]) / detFp;
  B[4] = (Fp[0] * Fp[8] - Fp[2] * Fp[6]) / detFp;
  B[5] = (Fp[2] * Fp[3] - Fp[0] * Fp[5]) / detFp;
  B[6] = (Fp[3] * Fp[7] - Fp[4] * Fp[6]) / detFp;
  B[7] = (Fp[1] * Fp[6] - Fp[0] * Fp[7]) / detFp;
  B[8] = (Fp[0] * Fp[4] - Fp[1] * Fp[3]) / detFp;
  double Fe[9];
  for (int i = 0; i < 3; i++)
    for (int j = 0; j < 3; j++) {
      Fe[3 * i + j] = 0.0;
      for (int k = 0; k < 3; k++)
        Fe[3 * i + j] += point->F_end[3 * i + k] * B[3 * k + j];
    }

  const double J = determinant(Fe);
  if (!(J > 0.0)) {
    snprintf(message, PRISMS_ECP_MESSAGE_CAPACITY, "det(Fe) = %g is not positive", J);
    return PRISMS_ECP_FAIL;
  }

  /* E = (Fe^T Fe - I)/2, S = C:E, energy = S:E/2 */
  double E[9];
  for (int i = 0; i < 3; i++)
    for (int j = 0; j < 3; j++) {
      E[3 * i + j] = (i == j) ? -0.5 : 0.0;
      for (int k = 0; k < 3; k++)
        E[3 * i + j] += 0.5 * Fe[3 * k + i] * Fe[3 * k + j];
    }
  const double *C = sample_stiffness(phase, point);
  double S[9], energy = 0.0;
  for (int i = 0; i < 9; i++) {
    S[i] = 0.0;
    for (int k = 0; k < 9; k++)
      S[i] += C[9 * i + k] * E[k];
    energy += 0.5 * S[i] * E[i];
  }

  /* PK1 = Fe S B^T and the Cauchy stress Fe S Fe^T / J */
  double BSBt[9];
  for (int i = 0; i < 3; i++)
    for (int j = 0; j < 3; j++) {
      double p = 0.0, t = 0.0, q = 0.0;
      for (int a = 0; a < 3; a++)
        for (int b = 0; b < 3; b++) {
          p += Fe[3 * i + a] * S[3 * a + b] * B[3 * j + b];
          t += Fe[3 * i + a] * S[3 * a + b] * Fe[3 * j + b];
          q += B[3 * i + a] * S[3 * a + b] * B[3 * j + b];
        }
      point->PK1[3 * i + j] = p;
      point->cauchy[3 * i + j] = t / J;
      BSBt[3 * i + j] = q;
    }

  /* dP_ij/dF_kl = delta_ik (B S B^T)_lj + Fe_ia B_jb C_abcd Fe_kc B_ld */
  if (point->dPdF) {
    double G[81];
    for (int a = 0; a < 3; a++)
      for (int b = 0; b < 3; b++)
        for (int k = 0; k < 3; k++)
          for (int l = 0; l < 3; l++) {
            double g = 0.0;
            for (int c = 0; c < 3; c++)
              for (int d = 0; d < 3; d++)
                g += C[27 * a + 9 * b + 3 * c + d] * Fe[3 * k + c] * B[3 * l + d];
            G[27 * a + 9 * b + 3 * k + l] = g;
          }
    for (int i = 0; i < 3; i++)
      for (int j = 0; j < 3; j++)
        for (int k = 0; k < 3; k++)
          for (int l = 0; l < 3; l++) {
            double sum = (i == k) ? BSBt[3 * l + j] : 0.0;
            for (int a = 0; a < 3; a++)
              for (int b = 0; b < 3; b++)
                sum += Fe[3 * i + a] * B[3 * j + b] * G[27 * a + 9 * b + 3 * k + l];
            point->dPdF[27 * i + 9 * j + 3 * k + l] = sum;
          }
  }

  memcpy(point->Fe_end, Fe, 9 * sizeof(double));
  memcpy(point->Fp_end, Fp, 9 * sizeof(double));
  memcpy(point->state_end, point->state, phase->n_state * sizeof(double));
  if (energy > point->state_end[0])
    point->state_end[0] = energy;
  point->outputs_end[0] = energy;
  memcpy(point->slip_fractions_end, point->slip_fractions, phase->n_slip * sizeof(double));

  if (phase->model_data[WARN_SET] != 0.0 && in_increment(point, phase->model_data[WARN_AT])) {
    snprintf(message, PRISMS_ECP_MESSAGE_CAPACITY,
             "warn_at=%g lies in this increment (time %g to %g)", phase->model_data[WARN_AT],
             point->time_start, point->time_start + point->dt);
    return PRISMS_ECP_WARN;
  }
  return PRISMS_ECP_OK;
}
