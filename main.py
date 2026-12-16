### Local imports. 
from src.auxiliary.file_structure import *
from src.estimation.run_functions import *
from src.estimation.multiarc import *
from src.estimation.analysis import *


### External library imports.
import numpy as np
import os


### Directories 
# Data directory. 
resultsDir  = "results/"
inputsDir   = 'inputs/'

if __name__ == "__main__":

    # Create day path. 
    dayPath = make_day_folder( path= 'results/' )
    # Create new set path. 

    # Read input file. 
    inputData = yamlInput.from_file( 'inputs/example_input.yaml' )

    ### Multiarc estimator. 
    """ estimator = multiArcEstimator(
        inputData= inputData,
        dayDir= dayPath
    )

    estimator.simulate_reality()
    estimator.simulate_observations()
    
    estimator.run_multiarc_estimation( 
        maxIters= 5,
        minResidual= 1e-10
    ) """

    ### Tudat estimation.
<<<<<<< HEAD
    estimatorTudat = setClass(
=======
    """ estimatorTudat = setClass(
>>>>>>> d7d17cb10f9d640bc79abee3bddb0ad4e32ad8ad
        resultsPath= 'results/',
        inputPath= 'inputs/example_input.yaml'
    )

<<<<<<< HEAD
    estimatorTudat.sweep()


    """ dataTudat = np.load( 'results/20261216/set_001/run_001/best_iteration.npz' )
    paramTudat = dataTudat[ 'parameters' ]
    print( np.size( paramTudat ) )
    print( sum( get_coefficient_index( 20 ) ) ) """
=======
    estimatorTudat.sweep() """


    dataTudat = np.load( 'results/20261216/set_001/run_001/best_iteration.npz' )
    paramTudat = dataTudat[ 'parameters' ]
    print( np.size( paramTudat ) )
    print( sum( get_coefficient_index( 20 ) ) )
>>>>>>> d7d17cb10f9d640bc79abee3bddb0ad4e32ad8ad

    """ 
    dataMulti = np.load( 'results/20261215/set_000/multiarc_014/best_iteration.npz' )
    
    corrMulti = get_correlation( dataMulti[ KEYHARMCOV ] )
    covHarmTudat = dataTudat['covariance'][23: ,23:]

    
    plot_harmonics_correlation(
        corrArr= dataMulti[ KEYHARMCOV ],
        degree= 20,
        filePath= 'results/20261215/set_002/run_001/',
        show= False
    )
    

    print( np.shape( dataMulti[ KEYHARMCOV ] ) )
    print( np.shape( covHarmTudat ) ) """

    # Correlation matrices. 
    """ data= np.load( 'results/20261215/set_000/multiarc_013/best_iteration.npz' )

    corrArr = get_correlation( data[ KEYHARMCOV ] )
    
    plot_harmonic_correlation_per_degree(
        corrArr= corrArr,
        degree= 10,
        filePath= 'results/20261215/set_000/multiarc_007/correlation.png',
        show= True
    ) """



    # Anomaly map results. 
    """ runDir = 'results/20261211/set_000/'
    realFile = GGRX420L


    estimatedFile = 'results/20261211/set_000/iters_log/estimated_harmonics_iteration_003.csv'
    referenceFile = 'results/20261211/set_000/iters_log/estimated_harmonics_iteration_000.csv'

    realHarms = harmonicsClass.from_file( realFile )
    refHarms = harmonicsClass.from_file( referenceFile )
    estimatedHarms = harmonicsClass.from_file( estimatedFile )

    deltaStart = realHarms.from_difference( refHarms )
    deltaFinal = realHarms.from_difference( estimatedHarms )
    
    #realPysh    = pyshtoolsClass.from_harmonicsClass( realHarms )
    estimatedPish = pyshtoolsClass.from_harmonicsClass( estimatedHarms )
    deltaStartPsh = pyshtoolsClass.from_harmonicsClass( deltaStart )
    deltaFinalPsh = pyshtoolsClass.from_harmonicsClass( deltaFinal )

    #realPysh.plot_gravity_anomaly( title= '', show= True )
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