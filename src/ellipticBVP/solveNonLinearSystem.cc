//solve non linear system of equations for ellipticBVP class
#include "../../include/ellipticBVP.h"
#include <limits>
#include <algorithm>

//solve non-linear system of equations
template <int dim>
bool ellipticBVP<dim>::solveNonLinearSystem(){
  //residuals
  double relNorm=1.0, initialNorm=1.0e-16, currentNorm=0.0;
  // Relative test against the increment's first residual; initialNorm is a running maximum.
  double iteration0Norm=0.0;
  bool nonlinearConverged=false;
  double lastConvergenceRatio=1.0;
  // Indentation only: why an iterate that met the residual tolerance did not converge.
  const char *activeSetUnconfirmed=nullptr;
  const bool toleranceRequested = (userInputs.relNonLinearTolerance > 0.0 ||
                                   userInputs.absNonLinearTolerance > 0.0);

  // Armijo backtracking on 0.5||R||^2: with J du = -R the test is
  // ||R(u + a du)|| <= (1 - c a)||R(u)||. Skipped when the active set changed, which changes R.
  const bool lineSearch = userInputs.useLineSearch;
  vectorType solutionBeforeUpdate, newtonUpdate;
  if (lineSearch) {
    solutionBeforeUpdate.reinit(locally_owned_dofs, mpi_communicator);
    newtonUpdate.reinit(locally_owned_dofs, mpi_communicator);
  }
  double residualNormBeforeUpdate=-1.0;  // < 0 means there is no pending update to judge
  double lineSearchAlpha=1.0;
  unsigned int lineSearchBacktracks=0;
  unsigned int updateIteration=0;        // which iteration produced the pending update
  // Assembly advances these, so a rejected update restores them.
  unsigned int savedTimeCounterNeumann=0, savedFreezeOutIterations=0;
  unsigned int savedExtraNonLinearIterations=0, savedOldActiveSetSize=0;
  IndexSet savedOldActiveSet;
  //INDENTATION
  unsigned int extra_non_linear_iterations=0;
  //non linear iterations
  char buffer[200];
  currentIteration=0;
  // The active-set freeze is per increment.
  freeze_out_iterations=0;
  // Per increment: residual scales differ between increments.
  linearForcingTerm = -1.0;
  previousResidualNorm = -1.0;
  // Saturating: the -1 default is UINT_MAX.
  auto iterationCap = [&]() -> unsigned int {
    const unsigned int cap   = userInputs.maxNonLinearIterations;
    const unsigned int extra = extra_non_linear_iterations;
    return (cap > std::numeric_limits<unsigned int>::max() - extra)
             ? std::numeric_limits<unsigned int>::max()
             : cap + extra;
  };
  // With a tolerance, the iterate from the last allowed solve is assembled and tested as well.
  // Without one it is not: that assembly would overwrite the model state the increment keeps.
  while (currentIteration < iterationCap() ||
         (toleranceRequested && currentIteration > 0 && currentIteration == iterationCap())){
    //call updateBeforeIteration, if any
    updateBeforeIteration();

    // Read before assemble(), which decrements the freeze counter.
    const bool activeSetFrozenThisIteration =
        userInputs.enableIndentationBCs && (freeze_out_iterations > 0);

    // Captured before assemble() and the arming block below change them.
    if (lineSearch) {
      savedTimeCounterNeumann = timeCounter_Neumann;
      savedFreezeOutIterations = freeze_out_iterations;
      savedExtraNonLinearIterations = extra_non_linear_iterations;
      savedOldActiveSetSize = old_active_set_size;
      savedOldActiveSet = old_active_set;
    }

    //Calling assemble
    #if ((DEAL_II_VERSION_MAJOR < 9)||((DEAL_II_VERSION_MINOR < 3)&&(DEAL_II_VERSION_MAJOR==9)))
    computing_timer.enter_section("assembly");
    assemble();
    computing_timer.exit_section("assembly");
    #else
    computing_timer.enter_subsection("assembly");
    assemble();
    computing_timer.leave_subsection("assembly");
    #endif

    bool updateRejected=false;
    if (!resetIncrement){
      //Calculate residual norms and check for convergence
      currentNorm=residual.l2_norm();

      // An active-set change changes the residual function, so its norms are not comparable.
      // The collective is unconditional so that no rank-local value gates it.
      if (userInputs.enableIndentationBCs) {
        unsigned int set_unchanged = (active_set == old_active_set) ? 1u : 0u;
        set_unchanged = Utilities::MPI::min(set_unchanged, mpi_communicator);
        active_set_changed = (set_unchanged == 0u);
      }
      else {
        active_set_changed = false;
      }

      // Judge the update before its residual enters the running norms.
      if (lineSearch && residualNormBeforeUpdate >= 0.0) {
        // Never damp the iteration-0 update: it carries the increment's prescribed boundary
        // displacement, and damping would apply only part of it.
        if (updateIteration == 0) {
          // no judgment possible; fall through and accept
        }
        else if (active_set_changed) {
          snprintf(buffer, sizeof(buffer),
            "line search: active set %u -> %u%s, Armijo test skipped for this step\n",
            old_active_set_size, active_set_size,
            (old_active_set_size == active_set_size) ? " (membership, same size)" : "");
          pcout << buffer;
        }
        else {
          const double armijoLimit = (1.0 - userInputs.lineSearchArmijoConstant*lineSearchAlpha)
                                     * residualNormBeforeUpdate;
          if (currentNorm > armijoLimit) {
            if (lineSearchBacktracks < userInputs.maxLineSearchBacktracks) {
              const double rejected = lineSearchAlpha;
              lineSearchAlpha *= 0.5;
              ++lineSearchBacktracks;
              solution = solutionBeforeUpdate;
              solution.add(lineSearchAlpha, newtonUpdate);
              solutionWithGhosts = solution;
              timeCounter_Neumann = savedTimeCounterNeumann;
              freeze_out_iterations = savedFreezeOutIterations;
              extra_non_linear_iterations = savedExtraNonLinearIterations;
              old_active_set_size = savedOldActiveSetSize;
              old_active_set = savedOldActiveSet;
              // Not restored: continuumPlasticity's enhanced-strain Alpha.
              updateRejected = true;
              snprintf(buffer, sizeof(buffer),
                "line search: alpha %6.4f rejected [residual: %8.2e, Armijo limit: %8.2e], retrying alpha %6.4f\n",
                rejected, currentNorm, armijoLimit, lineSearchAlpha);
              pcout << buffer;
            }
            else {
              snprintf(buffer, sizeof(buffer),
                "line search: %u backtracks exhausted, accepting alpha %6.4f [residual: %8.2e]\n",
                lineSearchBacktracks, lineSearchAlpha, currentNorm);
              pcout << buffer;
            }
          }
        }
        if (!updateRejected) {
          residualNormBeforeUpdate=-1.0;
          lineSearchAlpha=1.0;
          lineSearchBacktracks=0;
        }
      }

      if (!updateRejected) {
      initialNorm=std::max(initialNorm, currentNorm);
      relNorm=currentNorm/initialNorm;
      if (currentIteration == 0) iteration0Norm = currentNorm;
      //print iteration information
      sprintf(buffer,
        "nonlinear iteration %3u [current residual: %8.2e, initial residual: %8.2e, relative residual: %8.2e]\n",
        currentIteration,
        currentNorm,
        initialNorm,
        relNorm);
        pcout << buffer;

        const double convergenceRatio = (iteration0Norm > 0.0) ? (currentNorm/iteration0Norm) : relNorm;
        lastConvergenceRatio = convergenceRatio;
        const bool residual_converged = currentIteration > 0 &&
            ((userInputs.relNonLinearTolerance > 0.0 && convergenceRatio < userInputs.relNonLinearTolerance) ||
             (userInputs.absNonLinearTolerance > 0.0 && currentNorm < userInputs.absNonLinearTolerance));
        if (residual_converged && !userInputs.enableIndentationBCs) {
          pcout << "nonlinear solve converged\n";
          nonlinearConverged = true;
          break;
        }
        // Indentation: residual converged and the active set unchanged, compared as sets. Not while
        // the freeze holds the set fixed.
        if (residual_converged && userInputs.enableIndentationBCs &&
            currentIteration > 1 && !activeSetFrozenThisIteration) {
          unsigned int set_unchanged = (active_set == old_active_set) ? 1u : 0u;
          set_unchanged = Utilities::MPI::min(set_unchanged, mpi_communicator);
          if (set_unchanged == 1u) {
            pcout << "nonlinear solve converged (residual and active set stable)\n";
            nonlinearConverged = true;
            break;
          }
        }
        if (residual_converged && userInputs.enableIndentationBCs)
          activeSetUnconfirmed = activeSetFrozenThisIteration ? "was still frozen"
                               : active_set_changed ? "changed in the last iteration"
                               : "cannot be compared before iteration 2";
        else
          activeSetUnconfirmed = nullptr;

        // The iterate from the last allowed solve is only tested.
        if (currentIteration == iterationCap()) break;

        // Displacement anchor for a damped retake.
        if (lineSearch) {
          solutionBeforeUpdate = solution;
          residualNormBeforeUpdate = currentNorm;
          updateIteration = currentIteration;
        }

        // Eisenstat-Walker forcing term, choice 2 (gamma 0.9, alpha 2), floored at the deck's
        // relative linear tolerance.
        if (userInputs.adaptiveLinearTolerance) {
          // Capped at 1e-2, not the published 0.9: looser solves did not reduce the residual on the
          // decks tried. The published safeguard (eta >= gamma*eta_prev^2 when that exceeds 0.1) is
          // omitted: under this cap gamma*eta_prev^2 is at most 9e-5, so it cannot trigger.
          const double etaMax = 1.0e-2;
          const double etaFloor = userInputs.relLinearSolverTolerance;
          double eta;
          if (previousResidualNorm <= 0.0 || currentNorm <= 0.0) {
            // First solve of the increment: no ratio yet.
            eta = etaMax;
          }
          else {
            const double ratio = currentNorm / previousResidualNorm;
            eta = 0.9 * ratio * ratio;
          }
          linearForcingTerm = std::min(etaMax, std::max(etaFloor, eta));
        }
        else {
          linearForcingTerm = -1.0;   // solveLinearSystem falls back to the deck constant
        }
        previousResidualNorm = currentNorm;

        //if not converged, solveLinearSystem Ax=b
        #if ((DEAL_II_VERSION_MAJOR < 9)||((DEAL_II_VERSION_MINOR < 3)&&(DEAL_II_VERSION_MAJOR==9)))
        computing_timer.enter_section("solve");
        solveLinearSystem(constraints, jacobian, residual, solution, solutionWithGhosts, solutionIncWithGhosts);
        computing_timer.exit_section("solve");
        #else
	computing_timer.enter_subsection("solve");
        solveLinearSystem(constraints, jacobian, residual, solution, solutionWithGhosts, solutionIncWithGhosts);
        computing_timer.leave_subsection("solve");
        #endif

        if (lineSearch) {
          // newtonUpdate = solution - solutionBeforeUpdate: the undamped (alpha = 1) update.
          newtonUpdate = solution;
          newtonUpdate -= solutionBeforeUpdate;
          lineSearchAlpha = 1.0;
          lineSearchBacktracks = 0;
        }

	currentIteration++;
      }
      }
      // A rejected update's iteration is discarded, so its after-iteration effects must not land.
      if (!updateRejected) {
      // updateRejected is rank-uniform, as the collective below requires.
      //call updateAfterIteration, if any
      if (userInputs.enableIndentationBCs){

          // Min-reduced so every rank takes the same branch below.
          if (currentIteration>1)
          {
          unsigned int set_unchanged_iter = (active_set == old_active_set) ? 1u : 0u;
          set_unchanged_iter = Utilities::MPI::min(set_unchanged_iter, mpi_communicator);
          if (set_unchanged_iter == 0u)
          {
              // The freeze is armed only where extra iterations are granted.
              if (extra_non_linear_iterations > userInputs.activeSetExtraIterationLimit)
                  pcout << "active set not converging: extra iterations "
                        << extra_non_linear_iterations << " exceed the limit of "
                        << userInputs.activeSetExtraIterationLimit
                        << "; no further extra iterations are granted and the set is not frozen.\n";
              else
              {
                freeze_out_iterations = userInputs.freezeActiveSetSteps;
                extra_non_linear_iterations += userInputs.freezeActiveSetSteps + 1;
                pcout << "Allowing extra non-linear iteration for Active Set change "
                      <<old_active_set_size<<"-->"<<active_set_size
                      <<((old_active_set_size==active_set_size)?" (membership, same size)":"")
                      <<"\n";
              }
          }
          }
//          if ((currentIteration == 0)&&(userInputs.freezeActiveSetNewIteration))
//              freeze_out_iterations = 1;
          old_active_set_size=active_set_size;
          old_active_set = active_set;
      }

      updateAfterIteration();
      }
    }

    //check if maxNonLinearIterations reached
    // Without a tolerance the loop runs a fixed number of iterations, so the cap is not a failure.
    if (toleranceRequested && !nonlinearConverged) {
      if (activeSetUnconfirmed) {
        snprintf(buffer, sizeof(buffer),
          "nonlinear solve met the residual tolerance in %3u iterations, but the indentation "
          "active set %s\n",
          currentIteration, activeSetUnconfirmed);
      }
      else if (userInputs.relNonLinearTolerance > 0.0) {
        snprintf(buffer, sizeof(buffer),
          "nonlinear solve did NOT reach tolerance in %3u iterations [residual / iteration-0 "
          "residual: %8.2e, requested relative: %8.2e]\n",
          currentIteration, lastConvergenceRatio, userInputs.relNonLinearTolerance);
      }
      else {
        snprintf(buffer, sizeof(buffer),
          "nonlinear solve did NOT reach tolerance in %3u iterations [absolute residual: %8.2e, "
          "requested absolute: %8.2e]\n",
          currentIteration, currentNorm, userInputs.absNonLinearTolerance);
      }
      pcout << buffer;
    }

    //update old solution to new converged solution
    oldSolution=solution;
    return !(toleranceRequested && !nonlinearConverged);
  }
  #include "../../include/ellipticBVP_template_instantiations.h"
