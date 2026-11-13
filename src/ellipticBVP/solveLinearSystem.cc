//solve Ax=b
#include "../../include/ellipticBVP.h"
#include <cmath>
#include <memory>

//solve linear system of equations AX=b using iterative solver
template <int dim>

#if ((DEAL_II_VERSION_MAJOR < 9)||((DEAL_II_VERSION_MINOR < 1)&&(DEAL_II_VERSION_MAJOR==9)))
void ellipticBVP<dim>::solveLinearSystem(ConstraintMatrix& constraintmatrix, matrixType& A, vectorType& b, vectorType& x, vectorType& xGhosts, vectorType& dxGhosts){
#else
void ellipticBVP<dim>::solveLinearSystem(AffineConstraints<double>& constraintmatrix, matrixType& A, vectorType& b, vectorType& x, vectorType& xGhosts, vectorType& dxGhosts){
#endif

  vectorType completely_distributed_solutionInc (locally_owned_dofs, mpi_communicator);

  // Checked first: a non-finite target throws the same NoConvergence as an under-solve.
  const double bNorm = b.l2_norm();
  if (!std::isfinite(bNorm)) {
    std::cerr << "\nFATAL: linear system right-hand side is not finite (l2 norm "
              << bNorm << ") at increment " << currentIncrement << ", nonlinear iteration "
              << currentIteration << ".\n";
    MPI_Abort(mpi_communicator, 1);
  }
  // The forcing term is a reduction of the residual the solver measures (ReductionControl).
  // Otherwise a fixed SolverControl target.
  const double forcing = (linearForcingTerm > 0.0) ? linearForcingTerm
                                                   : userInputs.relLinearSolverTolerance;
  std::unique_ptr<SolverControl> control;
  if (linearForcingTerm > 0.0) {
    control = std::make_unique<ReductionControl>(userInputs.maxLinearSolverIterations,
                                                 userInputs.relLinearSolverTolerance*bNorm,
                                                 forcing);
  }
  else {
    control = std::make_unique<SolverControl>(userInputs.maxLinearSolverIterations, forcing*bNorm);
  }
  SolverControl &solver_control = *control;
  // BiCG with BoomerAMG diverged to NaN in testing. cg needs a symmetric positive definite
  // matrix, which the crystal plasticity tangent is not in general.
  std::unique_ptr<PETScWrappers::SolverBase> solver;
  if (userInputs.krylovMethod == "cg") {
    solver = std::make_unique<PETScWrappers::SolverCG>(solver_control, mpi_communicator);
  }
  else if (userInputs.krylovMethod == "bicgstab") {
    solver = std::make_unique<PETScWrappers::SolverBicgstab>(solver_control, mpi_communicator);
  }
  else if (userInputs.krylovMethod == "gmres") {
    solver = std::make_unique<PETScWrappers::SolverGMRES>(solver_control, mpi_communicator);
  }
  else {
    solver = std::make_unique<PETScWrappers::SolverBiCG>(solver_control, mpi_communicator);
  }

  // Preconditioner Rebuild Interval: 0 builds once, N rebuilds every N solves.
  const unsigned int interval = userInputs.preconditionerRebuildInterval;
  if ((!preconditionerCache)
      || (preconditionerCacheKind != userInputs.linearPreconditioner)
      || (interval > 0 && solvesSincePreconditionerBuild >= interval)) {
    if (userInputs.linearPreconditioner == "amg") {
      // The matrix block size stays 1, so hypre coarsens across u/v/w. Nodal coarsening is
      // reachable only through PETSc options, e.g. -pc_hypre_boomeramg_numfunctions 3
      // -pc_hypre_boomeramg_nodal_coarsen 4.
      const PETScWrappers::PreconditionBoomerAMG::AdditionalData data(
          false, userInputs.amgStrongThreshold);
      preconditionerCache = std::make_unique<PETScWrappers::PreconditionBoomerAMG>(A, data);
    }
    else if (userInputs.linearPreconditioner == "block-jacobi") {
      preconditionerCache = std::make_unique<PETScWrappers::PreconditionBlockJacobi>(A);
    }
    else {
      preconditionerCache = std::make_unique<PETScWrappers::PreconditionJacobi>(A);
    }
    preconditionerCacheKind = userInputs.linearPreconditioner;
    solvesSincePreconditionerBuild = 0;
  }
  ++solvesSincePreconditionerBuild;

  //solve Ax=b
  try{
    solver->solve (A, completely_distributed_solutionInc, b, *preconditionerCache);
    char buffer[200];
    if (userInputs.adaptiveLinearTolerance) {
      snprintf(buffer, sizeof(buffer),
	      "linear system solved in %3u iterations [forcing %8.2e initial %8.2e last %8.2e]\n",
	      solver_control.last_step(), forcing,
	      solver_control.initial_value(), solver_control.last_value());
    }
    else {
      snprintf(buffer, sizeof(buffer),
	      "linear system solved in %3u iterations\n",
	      solver_control.last_step());
    }
    pcout << buffer;
  }
  catch (const SolverControl::NoConvergence &) {
    pcout << "\nWarning: solver did not converge in "
	  << solver_control.last_step()
	  << " iterations as per set tolerances. consider increasing maxSolverIterations or decreasing relSolverTolerance.\n";
  }
  catch (const std::exception &exc) {
    // Not recoverable: preconditioner setup runs inside KSPSolve and may leave the increment
    // partly written.
    std::cerr << "\nFATAL (rank-local): linear solve failed with krylov=" << userInputs.krylovMethod
              << " preconditioner=" << userInputs.linearPreconditioner << ": " << exc.what()
              << "\n";
    MPI_Abort(mpi_communicator, 1);
  }
  // The right-hand side was checked above; the matrix was not, so a non-finite entry in A
  // lands here as well as a solver breakdown.
  const double incNorm = completely_distributed_solutionInc.l2_norm();
  if (!std::isfinite(incNorm)) {
    std::cerr << "\nFATAL: the linear solve returned a non-finite increment (l2 norm "
              << incNorm << ") at increment " << currentIncrement << ", nonlinear iteration "
              << currentIteration << ", with krylov=" << userInputs.krylovMethod
              << " preconditioner=" << userInputs.linearPreconditioner << ".\n";
    MPI_Abort(mpi_communicator, 1);
  }
  constraintmatrix.distribute (completely_distributed_solutionInc);
  dxGhosts=completely_distributed_solutionInc;
  x+=completely_distributed_solutionInc;
  xGhosts=x;
}

//solve linear system of equations AX=b using iterative solver
//This method is for solving the linear system of equations that arise in
//the projection of scalar post-processing fields
template <int dim>
#if ((DEAL_II_VERSION_MAJOR < 9)||((DEAL_II_VERSION_MINOR < 1)&&(DEAL_II_VERSION_MAJOR==9)))
void ellipticBVP<dim>::solveLinearSystem2(ConstraintMatrix& constraintmatrix, matrixType& A, vectorType& b, vectorType& x, vectorType& xGhosts, vectorType& dxGhosts){
#else
void ellipticBVP<dim>::solveLinearSystem2(AffineConstraints<double>& constraintmatrix, matrixType& A, vectorType& b, vectorType& x, vectorType& xGhosts, vectorType& dxGhosts){
#endif
  vectorType completely_distributed_solutionInc (locally_owned_dofs_Scalar, mpi_communicator);
  const double bNorm = b.l2_norm();
  SolverControl solver_control(userInputs.maxLinearSolverIterations, userInputs.relLinearSolverTolerance*bNorm);
  PETScWrappers::SolverCG solver(solver_control, mpi_communicator);
  PETScWrappers::PreconditionJacobi preconditioner(A);

  // bNorm is collective, so every rank takes this branch.
  if (!std::isfinite(bNorm)) {
    pcout << "\nFATAL: projection right-hand side is not finite (l2 norm " << bNorm
          << ") at increment " << currentIncrement
          << ".\n";
    // MPI_Abort does not flush std::cout.
    std::cout.flush();
    MPI_Abort(mpi_communicator, 1);
  }

  //solve Ax=b
  try{
    solver.solve (A, completely_distributed_solutionInc, b, preconditioner);
  }
  catch (const SolverControl::NoConvergence &) {
    pcout << "\nWarning: projection solve did not converge in "
	  << solver_control.last_step()
	  << " iterations as per set tolerances. consider increasing maxSolverIterations or decreasing relSolverTolerance.\n";
  }
  catch (const std::exception &exc) {
    std::cerr << "\nFATAL (rank-local): projection solve failed at increment " << currentIncrement
              << ": " << exc.what()
              << "\n";
    MPI_Abort(mpi_communicator, 1);
  }
  constraintmatrix.distribute (completely_distributed_solutionInc);
  dxGhosts=completely_distributed_solutionInc;
  x+=completely_distributed_solutionInc;
  xGhosts=x;
}
#include "../../include/ellipticBVP_template_instantiations.h"
