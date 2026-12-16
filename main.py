### Local imports. 
from src.auxiliary.file_structure import *
from src.estimation.run_functions import *
from src.estimation.multiarc import *
from src.estimation.analysis import *
from src.environment.environment import LP150Q, GGRX420L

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
    if multi := True:
        estimator = multiArcEstimator(
            inputData= inputData,
            dayDir= dayPath,
            runDir= 'results/20261216/multiarc_001/'
        )

        #estimator.simulate_reality()
        #estimator.simulate_observations()
        
        estimator.run_multiarc_estimation( 
            maxIters= 5,
            minResidual= 1e-14,
            maxWorkers= 3 
        )

    if tudat := False:
        ### Tudat estimation.
        estimatorTudat = setClass(
            resultsPath= 'results/',
            inputPath= 'inputs/example_input.yaml'
        )

        estimatorTudat.sweep()


    """ plotter = observationPlotter( runDir= 'results/20261216/multiarc_008/' )
    plotter.get_propagation( )
    plotter.plot_observation_density( 
        title= 'observation density', 
        degreeSlice= 30,
        show= True ) """




    """ dataTudat = np.load( 'results/20261216/set_005/run_001/best_iteration.npz' )
    finalParams = dataTudat[ 'parameters' ] 

    harmonicsTudat = harmonicsClass.from_flat_arr( 
        finalParams[24:],
        degree= 10,
        gravityParameter= 4.90280012616e+12,
        referenceRadius= 1.738e+06 ) 
    harmonicsMulti = harmonicsClass.from_file(
        'results/20261216/multiarc_007/best_harmonics.csv'
    )
    harmonicsRef = harmonicsClass.from_file( LP150Q )
    harmonicsReal = harmonicsClass.from_file( GGRX420L )

    harmonicsRef.truncate( 10 ) 

    errorBaseline = harmonicsReal.from_difference( harmonicsRef )
    errorTudat = harmonicsReal.from_difference( harmonicsTudat )
    errorMulti = harmonicsReal.from_difference( harmonicsMulti )
    difference = harmonicsMulti.from_difference( harmonicsTudat )

    errorBaselinePsh = pyshtoolsClass.from_harmonicsClass( errorBaseline )
    errorTudatPsh = pyshtoolsClass.from_harmonicsClass( errorTudat )
    errorMultiPsh = pyshtoolsClass.from_harmonicsClass( errorMulti )
    difference = pyshtoolsClass.from_harmonicsClass( difference )

    errorBaselinePsh.plot_gravity_anomaly( title= 'Baseline Anomaly Error',
        fileDir= 'results/20261216/', fileName= 'baseline_error.png', save= True )
    errorTudatPsh.plot_gravity_anomaly( title= 'Tudat Anomaly Error',
        fileDir= 'results/20261216/', fileName= 'tudat_error.png', save= True )
    errorMultiPsh.plot_gravity_anomaly( title= 'Multi Anomaly Error',
            fileDir= 'results/20261216/', fileName= 'multi_error.png', save= True )
    difference.plot_gravity_anomaly( title= 'Difference Between Multi and Tudat',
            fileDir= 'results/20261216/', fileName= 'difference.png', save= True ) """
    
    

    """ dataTudat = np.load( 'results/20261216/set_001/run_001/best_iteration.npz' )
    paramTudat = dataTudat[ 'parameters' ]
    print( np.size( paramTudat ) )
    print( sum( get_coefficient_index( 20 ) ) ) """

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