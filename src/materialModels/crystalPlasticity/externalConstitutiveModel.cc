#include "../../../include/crystalPlasticity.h"
#include <dlfcn.h>
#include <fstream>
#include <sstream>

//////////////////////////////////////////////////////////////////////////
//externalConstitutiveModel.cc loads a crystal plasticity constitutive model from a shared
//library at run time and calls it in place of the built-in model. The interface is
//include/prisms_external_cp.h; applications/externalConstitutiveModels/elastic is an example.
//////////////////////////////////////////////////////////////////////////

namespace
{
  //Reads n vectors, one per line, and normalizes them as init() does for the built-in model:
  //twice for phase 1 of a multiphase deck, whose vectors init() normalizes again when it copies
  //them, so the external model sees the same bits
  bool readSlipVectors(const std::string &fileName, unsigned int n, std::vector<double> &v,
    unsigned int normalizations)
  {
    std::ifstream file(fileName);
    std::string line;
    unsigned int id=0;
    v.assign(3*n,0.0);
    while (id<n && getline(file,line)){
      std::stringstream ss(line);
      ss >> v[3*id] >> v[3*id+1] >> v[3*id+2];
      for (unsigned int pass=0;pass<normalizations;pass++){
        const double norm=sqrt(v[3*id]*v[3*id]+v[3*id+1]*v[3*id+1]+v[3*id+2]*v[3*id+2]);
        for (unsigned int j=0;j<3;j++){
          v[3*id+j]=v[3*id+j]/norm;
        }
      }
      id++;
    }
    return id==n;
  }
}

template <int dim>
void crystalPlasticity<dim>::loadExternalModel()
{
  const userInputParameters &deck=this->userInputs;
  const std::string &path=deck.externalConstitutiveLibrary;
  if (path.empty()){
    return;
  }

  //Everything here runs on every rank, and the ranks agree on the outcome before anything else
  //is collective, so a failure on one rank cannot leave the others waiting. init() reads the
  //slip systems only later, inside the first assembly, hence the separate reading here.
  std::string error;
  std::vector<std::string> warnings;
  const unsigned int numberOfPhases=deck.enableMultiphase ? deck.numberofPhases : 1;
  externalPhases.resize(numberOfPhases);

  if (deck.enableAdvancedTwinModel){
    error="\"Advanced Twinning Model enabled\" is on, but the host's twinning is not passed to an external constitutive model; set it to false. A plug-in may model twinning in its own state variables.";
  }
  else if (!deck.enableUserMaterialModel){
    error="an external constitutive model reads its constants and state variables from the User Material keys: set 'Enable User Material Model' to true";
  }

  auto addPhase=[&](unsigned int k, bool enabled, bool twinning, unsigned int nSlip,
    const std::string &directionsFile, const std::string &normalsFile,
    const std::vector<std::vector<double> > &stiffness,
    unsigned int nConstants, const std::vector<double> &constants,
    unsigned int nState, const std::vector<double> &stateInitialValues){
    const std::string number=std::to_string(k);
    if (!error.empty()){
      return;
    }
    if (twinning){
      const std::string key=(k==1) ? "Twinning enabled" : "Twinning enabled "+number;
      error="\""+key+"\" is on for phase "+number+", but the host's twinning is not passed to an external constitutive model; set it to false. A plug-in may model twinning in its own state variables.";
      return;
    }
    if (!enabled){
      error="an external constitutive model reads its constants and state variables from the User Material keys: set 'Enable User Material Model "+number+"' to true";
      return;
    }
    if (constants.size()<nConstants || (nState>0 && stateInitialValues.size()<nState)){
      error="phase "+number+" declares "+std::to_string(nConstants)+" User Material Constants and "+std::to_string(nState)+" State Variables but lists "+std::to_string(constants.size())+" constants and "+std::to_string(stateInitialValues.size())+" initial values";
      return;
    }
    if (nSlip==numbers::invalid_unsigned_int){
      const std::string key=(k==1) ? "Number of Slip Systems" : "Number of Slip Systems "+number;
      error="\""+key+"\" is not set, and the external constitutive model cannot run phase "+number+" without it; declare it";
      return;
    }
    externalPhase &p=externalPhases[k-1];
    const unsigned int normalizations=(k==1 && deck.enableMultiphase) ? 2 : 1;
    if (!readSlipVectors(directionsFile,nSlip,p.slipDirections,normalizations) ||
        !readSlipVectors(normalsFile,nSlip,p.slipNormals,normalizations)){
      error="cannot read "+std::to_string(nSlip)+" slip directions and normals for phase "+number+" from "+directionsFile+" and "+normalsFile;
      return;
    }
    p.stiffness.resize(36);
    for (unsigned int i=0;i<6;i++){
      for (unsigned int j=0;j<6;j++){
        p.stiffness[6*i+j]=stiffness[i][j];
      }
    }
    p.ecp=prisms_ecp_phase();
    p.ecp.model=deck.externalConstitutiveModel.c_str();
    p.ecp.options=deck.externalConstitutiveOptions.c_str();
    p.ecp.n_constants=nConstants;
    p.ecp.constants=constants.data();
    p.ecp.n_state=nState;
    p.ecp.n_slip=nSlip;
    p.ecp.slip_directions=p.slipDirections.data();
    p.ecp.slip_normals=p.slipNormals.data();
    p.ecp.stiffness=p.stiffness.data();
  };

  addPhase(1,deck.enableUserMaterialModel1,deck.enableTwinning1,deck.numSlipSystems1,deck.slipDirectionsFile1,deck.slipNormalsFile1,
    deck.elasticStiffness1,deck.numberofUserMatConstants1,deck.UserMatConstants1,deck.numberofUserMatStateVar1,deck.UserMatStateVar1);
  if (numberOfPhases>=2){
    addPhase(2,deck.enableUserMaterialModel2,deck.enableTwinning2,deck.numSlipSystems2,deck.slipDirectionsFile2,deck.slipNormalsFile2,
      deck.elasticStiffness2,deck.numberofUserMatConstants2,deck.UserMatConstants2,deck.numberofUserMatStateVar2,deck.UserMatStateVar2);
  }
  if (numberOfPhases>=3){
    addPhase(3,deck.enableUserMaterialModel3,deck.enableTwinning3,deck.numSlipSystems3,deck.slipDirectionsFile3,deck.slipNormalsFile3,
      deck.elasticStiffness3,deck.numberofUserMatConstants3,deck.UserMatConstants3,deck.numberofUserMatStateVar3,deck.UserMatStateVar3);
  }
  if (numberOfPhases>=4){
    addPhase(4,deck.enableUserMaterialModel4,deck.enableTwinning4,deck.numSlipSystems4,deck.slipDirectionsFile4,deck.slipNormalsFile4,
      deck.elasticStiffness4,deck.numberofUserMatConstants4,deck.UserMatConstants4,deck.numberofUserMatStateVar4,deck.UserMatStateVar4);
  }

  decltype(&prisms_ecp_version) version=nullptr;
  decltype(&prisms_ecp_init_phase) initPhase=nullptr;
  decltype(&prisms_ecp_update) update=nullptr;
  if (error.empty()){
    void *library=dlopen(path.c_str(),RTLD_NOW|RTLD_LOCAL);
    if (!library){
      error="cannot load external constitutive library "+path+": "+dlerror();
    }
    else{
      version=reinterpret_cast<decltype(version)>(dlsym(library,"prisms_ecp_version"));
      initPhase=reinterpret_cast<decltype(initPhase)>(dlsym(library,"prisms_ecp_init_phase"));
      update=reinterpret_cast<decltype(update)>(dlsym(library,"prisms_ecp_update"));
      if (!version || !initPhase || !update){
        error=path+" does not export prisms_ecp_version, prisms_ecp_init_phase and prisms_ecp_update";
      }
      else if (version()!=PRISMS_ECP_VERSION){
        error=path+" implements external constitutive interface version "+std::to_string(version())+
          ", but this build of PRISMS-Plasticity requires version "+std::to_string(PRISMS_ECP_VERSION);
      }
    }
  }

  for (unsigned int k=0;k<numberOfPhases && error.empty();k++){
    char message[PRISMS_ECP_MESSAGE_CAPACITY]="";
    const int status=initPhase(&externalPhases[k].ecp,message);
    message[PRISMS_ECP_MESSAGE_CAPACITY-1]='\0';
    const std::string text="external constitutive model, phase "+std::to_string(k+1)+": "+message;
    if (status==PRISMS_ECP_WARN){
      warnings.push_back(text);
    }
    else if (status!=PRISMS_ECP_OK){
      error=text;
    }
  }

  const unsigned int ok=error.empty() ? 1 : 0;
  if (Utilities::MPI::min(ok,this->mpi_communicator)==0){
    throw std::runtime_error(error.empty() ? "the external constitutive model failed to load on another MPI rank" : error);
  }
  for (const std::string &warning : warnings){
    this->pcout << "WARNING: " << warning << "\n";
  }
  this->pcout << "Using external constitutive model '" << deck.externalConstitutiveModel << "' from " << path << "\n";
  externalUpdate=update;
}

template <int dim>
void crystalPlasticity<dim>::calculateExternalPlasticity(unsigned int cellID,
  unsigned int quadPtID, unsigned int StiffnessCalFlag)
{
  //The header's 3x3 and 81-entry layouts are those of FullMatrix<double> and
  //Tensor<4,3,double>, so the host's arrays are passed in place.
  FullMatrix<double> rotmat(dim,dim);
  odfpoint(rotmat,rot_conv[cellID][quadPtID]);

  prisms_ecp_point point;
  point.F_end=&F(0,0);
  point.Fe=&Fe_conv[cellID][quadPtID](0,0);
  point.Fp=&Fp_conv[cellID][quadPtID](0,0);
  point.rotation=&rotmat(0,0);
  point.state=stateVar_conv[cellID][quadPtID].begin();
  point.outputs=externalOutputs_conv[cellID][quadPtID].data();
  point.slip_fractions=slipfraction_conv[cellID][quadPtID].data();
  //Load factors count increments of delT; totalLoadFactor is the factor at this increment's
  //start. Without adaptive stepping they are exactly currentIncrement and 1.
  point.time_start=this->delT*this->totalLoadFactor;
  point.dt=this->delT*this->loadFactorSetByModel;
  point.PK1=&P(0,0);
  point.dPdF=(StiffnessCalFlag==1) ? &dP_dF[0][0][0][0] : nullptr;
  point.cauchy=&T(0,0);
  point.Fe_end=&Fe_iter[cellID][quadPtID](0,0);
  point.Fp_end=&Fp_iter[cellID][quadPtID](0,0);
  point.state_end=stateVar_iter[cellID][quadPtID].begin();
  point.outputs_end=externalOutputs_iter[cellID][quadPtID].data();
  point.slip_fractions_end=slipfraction_iter[cellID][quadPtID].data();
  point.step_cut=0.0;
  point.scratch=externalScratch[cellID][quadPtID].data();

  char message[PRISMS_ECP_MESSAGE_CAPACITY]="";
  int status=externalUpdate(&externalPhases[phase[cellID][quadPtID]-1].ecp,&point,message);
  message[PRISMS_ECP_MESSAGE_CAPACITY-1]='\0';
  std::string text=message;
  if (point.step_cut!=0.0){
    status=PRISMS_ECP_FAIL;
    text="the model set step_cut nonzero to request a step cut, but this host does not honor a step-cut request; a nonzero step_cut is a failure";
  }

  //One write per line, so lines from different ranks do not interleave
  if (status!=PRISMS_ECP_OK){
    std::cerr << std::string(status==PRISMS_ECP_WARN ? "WARNING" : "ERROR")+": external constitutive model, rank "+
      std::to_string(Utilities::MPI::this_mpi_process(this->mpi_communicator))+", cell "+std::to_string(cellID)+
      ", quadrature point "+std::to_string(quadPtID)+": "+text+"\n";
    if (status!=PRISMS_ECP_WARN){
      MPI_Abort(this->mpi_communicator,1);
    }
  }
}

#include "../../../include/crystalPlasticity_template_instantiations.h"
