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
from src.estimation.multiarc import *

from src.estimation.analysis import *

from src.observations.validation_models import \
    sstLinks, dsnXBandLinks, DSNSIGMA, DSNCOUNT, KBRRSIGMA, KBRRCOUNT

### External library imports.
import numpy as np
import os

### Tudat imports
from tudatpy.estimation.observations import \
    ObservationCollection
from tudatpy.dynamics.propagation import SingleArcSimulationResults
from tudatpy.estimation.estimation_analysis import EstimationOutput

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


    # Create day path. 
    dayPath = make_day_folder( path= 'results/' )
    # Create new set path. 
    setPath = make_folder( 
        path= dayPath,
        prefix= SETPREFIX,
        number= get_highest_folder(
            path= dayPath,
            prefix= SETPREFIX
        ) 
    )

    # Read input file. 
    inputData = yamlInput.from_file( 'inputs/example_input.yaml' )

    # Run multiarc estimate. 
    estimator = multiArcEstimator(
        inputData= inputData,
        setDir= setPath
    )

    estimator.simulate_reality()
    estimator.simulate_observations()
    
    estimator.run_multiarc_estimation( 
        maxIters= 3 )




    runDir = 'results/20261214/set_000/multiarc_001/'
    realFile = GGRX420L

    realHarms = harmonicsClass.from_file( realFile )
    realHarmsPysh = pyshtoolsClass.from_harmonicsClass( realHarms )
    realHarmsPysh.plot_gravity_anomaly( title= 'Real Harmonics',
        show= True )

    """ estimatedFile = 'results/20261214/set_000/multiarc_001/iters_log/estimated_harmonics_iteration_003.csv'
    referenceFile = 'results/20261214/set_000/multiarc_001/iters_log/estimated_harmonics_iteration_000.csv'

    realHarms = harmonicsClass.from_file( realFile )
    refHarms = harmonicsClass.from_file( referenceFile )
    estimatedHarms = harmonicsClass.from_file( estimatedFile )

    deltaStart = realHarms.from_difference( refHarms )
    deltaFinal = realHarms.from_difference( estimatedHarms )

    estimatedPish = pyshtoolsClass.from_harmonicsClass( estimatedHarms )
    deltaStartPsh = pyshtoolsClass.from_harmonicsClass( deltaStart )
    deltaFinalPsh = pyshtoolsClass.from_harmonicsClass( deltaFinal )


    estimatedPish.plot_gravity_anomaly( title= 'Estimated Anomaly', save= True,
                                        fileDir= runDir,fileName= 'estimated_anomaly.png' )
    deltaStartPsh.plot_gravity_anomaly( title= 'Initial Anomaly Error', save= True,
                                        fileDir= runDir,fileName= 'initial_anomaly.png' )
    deltaFinalPsh.plot_gravity_anomaly( title= 'Final Anomaly Error', save= True,
                                        fileDir= runDir, fileName= 'estimated_error_anomaly.png') """



    """ arc2Estimated = EstimationOutput.load_from_binary(
        'results/20261210/multiarcTest_001/arc_002/arc_estimate_out'
        )
    assert isinstance( arc2Estimated, EstimationOutput )
    print( arc2Estimated.final_parameters ) 
    arc2 = SingleArcSimulationResults.load_from_binary( 
        'results/20261210/multiarcTest_001/arc_002/arc_prop_results')
    print( arc2Estimated.final_parameters - result2array( arc2.state_history )[0,1:] ) """
    
    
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