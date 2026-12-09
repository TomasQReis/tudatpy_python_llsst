### Local imports. 
from src.environment.environment import *
from src.environment.moon_environment import moonEnvironment

from src.observations.n_way_doppler import \
    oneWayDopplerObservationsClass

from src.bodies.bodies import *
from src.bodies.roci_ab import *
from src.bodies.grail_spacecraft import grailList
from src.bodies.ground_stations import grazStation

from src.estimation.estimator_class import estimatorClass
from src.estimation.run_functions import *
""" from src.estimation.run_setups.zero_noise import \
    estimator, simDurationList, observationsList, observationsDict, stateOffset, \
    environmentReality """

from src.estimation.analysis import *

from src.observations.validation_models import \
    sstLinks, dsnXBandLinks, DSNSIGMA, DSNCOUNT, KBRRSIGMA, KBRRCOUNT

### External library imports.
import numpy as np

### Tudat imports

#
### Directories 
# Data directory. 
resultsDir  = "results/"
inputsDir   = 'inputs/'

if __name__ == "__main__":

    currentSet = setClass(
        resultsPath= resultsDir,
        inputPath= inputsDir + 'ref_sweep_input.yaml'
    )        

    currentSet.run_set()

    # TESTING

    """ from src.estimation.multiarc import multiArcEstimator

    # Create test environments. 
    testRun = runClass(
        inputPath= 'src/tests/files/multiarc_tests/test_input.yaml',
        runPath= 'src/tests/files/multiarc_tests/',
        parameter= ['env_properties','ref_env','step'],
        value= 20.0,
        runNum= 1
    )        

    testRun.make_essentials()
    testRun.run_reality()
    testRun.run_observations()
    testRun.make_estimator()

    estimator = multiArcEstimator(
        envRef= testRun.envRef,
        envReal= testRun.envReal,

        observationModelSettings= testRun.obsMerged.observationModelSettings,
        observationCollection= testRun.obsCollection
    )

    oldStates = estimator.envRef.spacecraftInitialStates.flatten()
    print( oldStates )
    estimator.initial_states( perArcIterations= 5 )
    print( estimator.arcEstOutput.final_parameters - oldStates ) """
    