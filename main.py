### Local imports. 
from src.auxiliary.file_structure import *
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
from tudatpy.estimation.observations import \
    ObservationCollection
from tudatpy.dynamics.propagation import SingleArcSimulationResults

#
### Directories 
# Data directory. 
resultsDir  = "results/"
inputsDir   = 'inputs/'

if __name__ == "__main__":

    """ currentSet = setClass(
        resultsPath= resultsDir,
        inputPath= inputsDir + 'example_input.yaml'
    )        

    currentSet.run_set() """



    # TESTING

    from src.estimation.multiarc import *

    inputData = yamlInput.from_file( 'inputs/example_input.yaml' )
    runPath = make_folder( path= 'results/20261210/', prefix= 'multiarcTest_', number= 1 )
    """ estimator = multiArcEstimator(
        inputData= inputData,
        runDir= runPath,
    )

    estimator.parse_input()
    estimator.simulate_reality()
    
    estimator.simulate_observations() """



    arcEstimator = perArcEstimator( inputData, 'results/20261210/multiarcTest_001/arc_001/' )
    arcEstimator.make_arc_environment( np.zeros(6) )
    arcEstimator.make_arc_estimator()

    
    
    #print( arcEstimator.get_arc_real_inital_state( ) )


    """ arc0 = SingleArcSimulationResults.load_from_binary( 'results/20261210/multiarcTest_001/arc_002/arc_prop_results')
    print( arcEstimator.get_arc_real_inital_state( ) - 
           result2array( arc0.state_history )[0,1:] ) 
    print( arcEstimator.get_arc_offset_initial_state( np.ones(6)*100 ) -
           result2array( arc0.state_history )[0,1:] ) """
    

    """ obsColl1 = ObservationCollection.load_from_binary('results/20261210/multiarcTest_001/arc_000/arc_obs')
    obsColl2 = ObservationCollection.load_from_binary('results/20261210/multiarcTest_001/arc_001/arc_obs')

    obsVals1, obsTimes1 = obsColl1.get_observations_and_times()
    obsVals2, obsTimes2 = obsColl2.get_observations_and_times()


    plt.plot( obsTimes1[0], obsVals1[0], label='arc1' )
    plt.plot( obsTimes2[0], obsVals2[0], label='arc2', linestyle= '-.')
    plt.legend()

    plt.show() """