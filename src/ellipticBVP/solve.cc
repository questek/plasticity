//solve method for ellipticBVP class
#include "../../include/ellipticBVP.h"

//loop over increments and solve each increment
template <int dim>
void ellipticBVP<dim>::solve(){
  pcout << "begin solve...\n\n";
  if (userInputs.relNonLinearTolerance <= 0.0 && userInputs.absNonLinearTolerance <= 0.0){
    pcout << "WARNING: no nonlinear solver tolerance configured (\"Relative nonLinear solver "
             "tolerance\" / \"Absolute nonLinear solver tolerance\"). The Newton loop will run a "
             "fixed "
          << userInputs.maxNonLinearIterations
          << " iterations per increment with no convergence test.\n\n";
  }
  bool success=true;
  //load increments
  unsigned int successiveIncs=0;

  // Unconverged increment: with adaptive time stepping, cut the step and retake it, aborting
  // once it cannot be cut; otherwise abort if the deck asks, else warn and go on.
  const double minimumLoadFactor = loadFactorSetByModel * 1.0e-3;

  // BiCG with BoomerAMG diverged to NaN in testing.
  AssertThrow(!(userInputs.linearPreconditioner == "amg" && userInputs.krylovMethod == "bicg"),
              ExcMessage("\"Linear Preconditioner = amg\" cannot be used with \"Krylov Method = "
                         "bicg\" (the default); use bicgstab or gmres with amg."));

  if (userInputs.enableAdaptiveTimeStepping){
    AssertThrow(userInputs.adaptiveLoadIncreaseFactor >= 1.0,
                ExcMessage("\"Adaptive load increase Factor\" must be >= 1 when adaptive time "
                           "stepping is enabled."));
    AssertThrow(userInputs.succesiveIncForIncreasingTimeStep >= 1.0,
                ExcMessage("\"Succesive increment for increasing time step\" must be >= 1 when "
                           "adaptive time stepping is enabled."));
    // The indenter path follows the increment number, not the load factor, so a cut retake
    // would fail the same way.
    AssertThrow(!userInputs.enableIndentationBCs,
                ExcMessage("\"Enable adaptive Time stepping\" is not supported with indentation BCs; "
                           "reduce \"Time increments\" or add key frames instead."));
    // Periodic BC displacements do not scale with the load factor either.
    AssertThrow(!userInputs.enablePeriodicBCs,
                ExcMessage("\"Enable adaptive Time stepping\" is not supported with periodic BCs; "
                           "reduce \"Time increments\" instead."));
    // These schedules follow the increment number, not the load factor, and a retake advances
    // the velocity-gradient deformation a second time.
    const std::pair<bool, const char *> incrementScheduledBCs[] = {
        {userInputs.enableTabularBCs, "Use Tabular BCs"},
        {userInputs.enableNeumannBCs, "Use Neumann BCs"},
        {userInputs.enableTorsionBCs, "Use Torsion BCs"},
        {userInputs.enableDICpipeline, "Use DIC pipeline"},
        {userInputs.enableCyclicLoading, "Enable cyclic loading"},
        {userInputs.useVelocityGrad, "Use velocity gradient BC"}};
    for (const auto &bc : incrementScheduledBCs)
      AssertThrow(!bc.first,
                  ExcMessage("\"Enable adaptive Time stepping\" is not supported with \"" +
                             std::string(bc.second) + "\"; it applies to simple and nodal "
                             "displacement BCs. Reduce \"Time increments\" instead."));
    AssertThrow(userInputs.adaptiveLoadStepFactor > 0.0 && userInputs.adaptiveLoadStepFactor < 1.0,
                ExcMessage("\"Adaptive load step factor\" must lie strictly between 0 and 1 when "
                           "adaptive time stepping is enabled."));
  }

  auto reportFailure = [&](const char *what){
    pcout << "\n*** increment " << currentIncrement << ": " << what << " ***\n";
  };

  if(userInputs.enableAdaptiveTimeStepping){
    // solveNonLinearSystem copies its last iterate into oldSolution even when unconverged.
    vectorType solutionAtAttemptStart(locally_owned_dofs, mpi_communicator);
    for (;totalLoadFactor<totalIncrements;){
      ++currentIncrement;
      loadFactorSetByModel=std::min(loadFactorSetByModel, totalIncrements-totalLoadFactor);
      pcout << "\nincrement: "  << currentIncrement << std::endl;
      char buffer[100];
      sprintf(buffer, "current load factor: %12.6e\ntotal load factor:   %12.6e\n", loadFactorSetByModel, totalLoadFactor);
      pcout << buffer;

      //call updateBeforeIncrement, if any
      updateBeforeIncrement();

      if (!userInputs.flagTaylorModel){
        solutionAtAttemptStart = solution;
        //solve time increment
        success=solveNonLinearSystem();
      }

      //call updateAfterIncrement, if any
      if ((success)||(userInputs.flagTaylorModel)){
        updateAfterIncrement();

        //update totalLoadFactor
        totalLoadFactor+=loadFactorSetByModel;

        //increase loadFactorSetByModel, if succesiveIncForIncreasingTimeStep satisfied.
        successiveIncs++;

        if (successiveIncs>=userInputs.succesiveIncForIncreasingTimeStep){
          loadFactorSetByModel*=userInputs.adaptiveLoadIncreaseFactor;
          char buffer1[100];
          sprintf(buffer1, "current increment increased. Restarting increment with loadFactorSetByModel: %12.6e\n", loadFactorSetByModel);
          pcout << buffer1;
        }
        #if ((DEAL_II_VERSION_MAJOR < 9)||((DEAL_II_VERSION_MINOR < 3)&&(DEAL_II_VERSION_MAJOR==9)))
        computing_timer.enter_section("postprocess");
        #else
	    computing_timer.enter_subsection("postprocess");
        #endif

        if (currentIncrement%userInputs.skipOutputSteps==0)
        if (userInputs.writeOutput) output();

        #if ((DEAL_II_VERSION_MAJOR < 9)||((DEAL_II_VERSION_MINOR < 3)&&(DEAL_II_VERSION_MAJOR==9)))
        computing_timer.exit_section("postprocess");
        #else
	    computing_timer.leave_subsection("postprocess");
        #endif

      }
      else{
        successiveIncs=0;
        // Not restored: continuumPlasticity's enhanced-strain Alpha.
        solution = solutionAtAttemptStart;
        solutionWithGhosts = solutionAtAttemptStart;
        const double cut = loadFactorSetByModel * userInputs.adaptiveLoadStepFactor;
        if (!(userInputs.adaptiveLoadStepFactor > 0.0) ||
            !(userInputs.adaptiveLoadStepFactor < 1.0) ||
            cut <= minimumLoadFactor){
          reportFailure("nonlinear solve did not converge and the load step cannot be cut further");
          AssertThrow(false, ExcMessage("adaptive load step underflow after a convergence failure"));
        }
        char buffer[200];
        snprintf(buffer, sizeof(buffer),
                 "increment %u did not converge; cutting load factor %12.6e -> %12.6e and retaking\n",
                 currentIncrement, loadFactorSetByModel, cut);
        pcout << buffer;
        loadFactorSetByModel = cut;
        --currentIncrement;   // the retake is the same increment, not the next one
      }
    }
    char buffer[100];
    sprintf(buffer, "\nfinal load factor  : %12.6e\n", totalLoadFactor);
    pcout << buffer;
  }
  else
    for (;currentIncrement<totalIncrements; ++currentIncrement){
    pcout << "\nincrement: "  << currentIncrement << std::endl;
    //call updateBeforeIncrement, if any
    updateBeforeIncrement();


    if (!userInputs.flagTaylorModel){
      //solve time increment
      success=solveNonLinearSystem();
    }

    if (!success && !userInputs.flagTaylorModel){
      if (userInputs.abortOnUnconvergedIncrement){
        reportFailure("nonlinear solve did not converge and \"Abort on unconverged increment\" is set");
        AssertThrow(false, ExcMessage("nonlinear solve did not converge"));
      }
      reportFailure("nonlinear solve did not converge; continuing with the unconverged state "
                    "(raise \"Maximum non linear iterations\", reduce \"Time increments\", or on "
                    "a simple-BC deck enable adaptive time stepping to retake at a cut load step; "
                    "set \"Abort on unconverged increment\" to make this fatal instead)");
      success = true;
    }

    //call updateAfterIncrement, if any
    if ((success)||(userInputs.flagTaylorModel)){
      updateAfterIncrement();

      //update totalLoadFactor
      totalLoadFactor+=loadFactorSetByModel;

      //increase loadFactorSetByModel, if succesiveIncForIncreasingTimeStep satisfied.
      successiveIncs++;
      //output results to file
      //
      #if ((DEAL_II_VERSION_MAJOR < 9)||((DEAL_II_VERSION_MINOR < 3)&&(DEAL_II_VERSION_MAJOR==9)))
      computing_timer.enter_section("postprocess");
      #else
      computing_timer.enter_subsection("postprocess");
      #endif

      //////////////////////TabularOutput Start///////////////
      std::vector<unsigned int> tabularTimeInputIncInt;
      std::vector<double> tabularTimeInputInc;
      if (userInputs.tabularOutput){

        tabularTimeInputInc=userInputs.tabularTimeOutput;
        for(unsigned int i=0;i<userInputs.tabularTimeOutput.size();i++){
          tabularTimeInputInc[i]=tabularTimeInputInc[i]/delT;
        }
        tabularTimeInputIncInt.resize(userInputs.tabularTimeOutput.size(),0);
        ///Converting to an integer always rounds down, even if the fraction part is 0.99999999.
        //Hence, I add 0.1 to make sure we always get the correct integer.
        for(unsigned int i=0;i<userInputs.tabularTimeOutput.size();i++){
          tabularTimeInputIncInt[i]=int(tabularTimeInputInc[i]+0.1);
        }
      }
      //////////////////////TabularOutput Finish///////////////
      if (((!userInputs.tabularOutput)&&((currentIncrement+1)%userInputs.skipOutputSteps==0))||((userInputs.tabularOutput)&& (std::count(tabularTimeInputIncInt.begin(), tabularTimeInputIncInt.end(), (currentIncrement+1))==1))){
        if (userInputs.writeOutput) output();
      }

      #if ((DEAL_II_VERSION_MAJOR < 9)||((DEAL_II_VERSION_MINOR < 3)&&(DEAL_II_VERSION_MAJOR==9)))
      computing_timer.exit_section("postprocess");
      #else
      computing_timer.leave_subsection("postprocess");
      #endif
    }
    else{
      successiveIncs=0;
    }
  }
}
#include "../../include/ellipticBVP_template_instantiations.h"
